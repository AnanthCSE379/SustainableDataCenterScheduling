"""Read-only, full-value comparison of local M100 raw data and project tables.

Run with Python 3.12: python tests/verify_dataset.py --source '/path/M100 dataset'
Only the small JSON evidence file is written. No training or table rebuilding.
"""
import argparse
import ast
import csv
import gc
import hashlib
import json
from pathlib import Path
import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
VERTIV = dict(zip([
    'actual_return_temp_setpoint', 'supply_temp_setpoint', 'return_air_temp',
    'supply_air_temp', 'fan_speed', 'compressor_utilization',
    'free_cooling_fluid_temp', 'free_cooling_valve_pos', 'free_cooling_status',
    'hot_gas_valve_pos', 'return_humidity', 'humidity_setpoint',
    'actual_return_humidity_setpoint', 'adjusted_humidity',
    'humidifier_utilization', 'dehumidifier_utilization', 'reheat_utilization',
    'filter_pressure_drop', 'underflow_static_pressure', 'ext_sensor_a_temp',
    'ext_sensor_a_humidity', 'ext_sensor_b_temp', 'ext_sensor_b_humidity',
    'ext_sensor_c_temp', 'ext_sensor_c_humidity'], [
    'Actual_Return_Air_Temperature_Set_Point', 'Supply_Air_Temperature_Set_Point',
    'Return_Air_Temperature', 'Supply_Air_Temperature', 'Fan_Speed',
    'Compressor_Utilization', 'Free_Cooling_Fluid_Temperature',
    'Free_Cooling_Valve_Open_Position', 'Free_Cooling_Status',
    'Hot_Water___Hot_Gas_Valve_Open_Position', 'Return_Humidity',
    'Humidity_Set_Point', 'Actual_Return_Humidity_Set_Point', 'Adjusted_Humidity',
    'Humidifier_Utilization', 'Dehumidifier_Utilization', 'Reheat_Utilization',
    'Filter_Pressure_Drop', 'Underflow_Static_Pressure',
    'Ext_Air_Sensor_A_Temperature', 'Ext_Air_Sensor_A_Humidity',
    'Ext_Air_Sensor_B_Temperature', 'Ext_Air_Sensor_B_Humidity',
    'Ext_Air_Sensor_C_Temperature', 'Ext_Air_Sensor_C_Humidity']))
FACILITY = {
    'pue': ('Pue', 'pue', 'generals'),
    'pue_sala_n': ('Pue', 'pue_sala_n', 'generals'),
    'it_power_kw': ('Tot_ict', 'pue', 'generals'),
    'cdz_power_kw': ('Tot_cdz', 'pue', 'generals'),
    'dcie': ('Dcie', 'pue', 'generals'),
    'cumulative_energy_mwh': ('Mwh', 'cabina-misure', 'b-c'),
    'total_facility_mw': ('Mw', 'cabina-misure', 'b-c'),
}
POWER = {
    'node_power_consumption': ('ps0_input_power', 'ps1_input_power'),
    'cpu_power_consumption': ('p0_power', 'p1_power'),
    'mem_power_consumption': ('p0_mem_power', 'p1_mem_power'),
}
ABSENT = np.iinfo(np.int32).min
NULL = ABSENT + 1


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read_metric(raw, plugin, metric, evidence):
    files = sorted((raw / f'plugin={plugin}/metric={metric}').rglob('*.parquet'))
    if not files:
        raise ValueError(f'Missing source metric: {plugin}/{metric}')
    for path in files:
        key = str(path.relative_to(raw.parent))
        if key not in evidence:
            evidence[key] = dict(bytes=path.stat().st_size, sha256=digest(path),
                                 rows=pq.ParquetFile(path).metadata.num_rows)
    return pd.concat([pq.ParquetFile(p).read().to_pandas() for p in files], ignore_index=True)


def clean(frame, keys):
    frame = frame.drop_duplicates()
    assert not frame[keys].isna().any().any(), f'Null source keys: {keys}'
    assert not frame.duplicated(keys).any(), f'Conflicting source keys: {keys}'
    return frame


def equal_column(expected, actual, name):
    expected = pa.array(expected, type=actual.type, from_pandas=True)
    assert expected.equals(actual.combine_chunks()), f'Value mismatch: {name}'


def walltime(value):
    if value is None or pd.isna(value):
        return None
    value = str(value)
    if value.upper() in {'UNLIMITED', 'INFINITE', 'NOT_SET', 'N/A', ''}:
        return None
    day, sep, clock = value.partition('-')
    bits = [int(x) for x in (clock if sep else day).split(':')]
    if sep:
        seconds = int(day)*86400 + sum(x*y for x, y in zip(bits, [3600, 60, 1]))
    else:
        seconds = sum(x*y for x, y in zip(bits, {1: [60], 2: [60, 1], 3: [3600, 60, 1]}[len(bits)]))
    return (seconds + 59)//60


def tres(value, resource):
    if value is None or pd.isna(value):
        return None
    for token in str(value).split(','):
        key, sep, number = token.strip().partition('=')
        if sep and key == resource:
            if resource != 'mem':
                return int(number)
            match = re.fullmatch(r'([\d.]+)([KMGT]?)', number, re.I)
            return int(np.ceil(float(match[1]) * {'': 1, 'K': 1/1024, 'M': 1, 'G': 1024, 'T': 1024**2}[match[2].upper()]))
    return None


def gpu_per_node(value):
    if value is None or pd.isna(value):
        return None
    matches = [re.fullmatch(r'(?:gres/)?gpu(?::[^:,=]+)?[:=](\d+)', t.strip())
               for t in str(value).split(',')]
    counts = [int(m[1]) for m in matches if m]
    return sum(counts) if counts else None


def job_metadata(raw, table, start, stop, cooling_start, sources):
    frame = clean(read_metric(raw, 'job_table', 'job_info_marconi100', sources), ['job_id'])
    nodes = frame.nodes.map(lambda x: ast.literal_eval(x) if isinstance(x, str) else ([] if x is None else x))
    valid = frame.start_time.notna() & frame.end_time.notna() & (frame.end_time > frame.start_time) & nodes.map(bool)
    in_month = valid & (frame.start_time >= start) & (frame.start_time < stop)
    selected = in_month & (frame.start_time >= cooling_start)
    info = dict(raw_rows=len(frame), selected_rows=int(selected.sum()),
                invalid_or_empty_nodes=int((~valid).sum()), valid_outside_month=int((valid & ~in_month).sum()),
                excluded_before_cooling=int((in_month & ~selected).sum()))
    omitted = ['resv_name', 'sockets_per_node', 'dependency', 'sched_nodes', 'array_job_id', 'nice', 'contiguous', 'wckey']
    info['omitted_nonnull_fields_selected'] = {c: int(frame.loc[selected, c].notna().sum()) for c in omitted}
    info['carry_in_raw_rows'] = int((valid & (frame.start_time < start) & (frame.end_time > start)).sum())
    frame = frame.loc[selected].copy()
    frame['nodes'] = nodes.loc[selected]
    frame = frame.sort_values(['start_time', 'job_id']).reset_index(drop=True)
    assert len(frame) == table.num_rows, 'Selected job count mismatch'
    assert not table['job_id'].to_pandas().duplicated().any(), 'Duplicate output job IDs'
    aliases = dict(cores_alloc_layout='cpus_alloc_layout', cores_allocated='cpus_allocated', cores_per_task='cpus_per_task')
    expected = {c: frame[aliases.get(c, c)] if aliases.get(c, c) in frame else [None]*len(frame)
                for c in table.column_names if c not in POWER}
    expected['nodes'] = frame.nodes
    expected['rack_ids'] = frame.nodes.map(lambda ns: sorted({int(n)//20 for n in ns}))
    expected['run_time'] = (frame.end_time-frame.start_time).dt.total_seconds()
    expected['time_limit'] = frame.time_limit.where(frame.time_limit.notna(), frame.time_limit_str.map(walltime))
    for side in ['req', 'alloc']:
        for field, key in [('num_cores', 'cpu'), ('num_nodes', 'node'), ('num_gpus', 'gres/gpu'), ('mem', 'mem')]:
            expected[f'{field}_{side}'] = frame[f'tres_{side}_str'].map(lambda x: tres(x, key))
    for field, source in [('num_nodes_alloc', 'num_nodes'), ('num_cores_alloc', 'num_cpus')]:
        expected[field] = expected[field].where(expected[field].notna(), frame[source])
    request_nodes = expected['num_nodes_req'].where(expected['num_nodes_req'].notna(), expected['num_nodes_alloc'])
    expected['num_gpus_req'] = expected['num_gpus_req'].where(expected['num_gpus_req'].notna(), frame.tres_per_node.map(gpu_per_node)*request_nodes)
    for name, values in expected.items():
        if pa.types.is_string(table[name].type):
            values = pd.Series(values).map(lambda x: None if pd.isna(x) else str(x))
        equal_column(values, table[name], name)
    jobs = table.to_pandas()
    assert (jobs.submit_time <= jobs.start_time).all(), 'Submission after execution'
    assert (jobs.nodes.map(len) == jobs.num_nodes_alloc).all(), 'Node allocation count mismatch'
    assert all(len(ns) == len(set(ns)) and all(0 <= n < 980 for n in ns) for ns in jobs.nodes), 'Invalid nodes'
    excess = jobs.run_time - jobs.time_limit*60
    info.update(compared_metadata_columns=len(expected), mismatches=0,
                submit_min=str(jobs.submit_time.min()), start_min=str(jobs.start_time.min()),
                start_max=str(jobs.start_time.max()), end_max=str(jobs.end_time.max()),
                state_counts={str(k): int(v) for k, v in jobs.job_state.value_counts().items()},
                nulls={c: int(jobs[c].isna().sum()) for c in jobs if c not in ['nodes', 'rack_ids']},
                runtime_exceeds_walltime=int((excess > 0).sum()), max_walltime_excess_seconds=int(excess.max()),
                jobs_ending_after_source_month=int((jobs.end_time >= stop).sum()))
    return jobs, info


def sensors(raw, folder, suffix, start, stop, sources):
    cooling = pq.ParquetFile(folder/f'cooling_vertiv_{suffix}.parquet').read().to_pandas()
    assert len(cooling.columns) == 27 and not cooling.duplicated(['timestamp', 'device']).any()
    index = pd.MultiIndex.from_frame(cooling[['timestamp', 'device']])
    union = None
    info = dict(rows=len(cooling), compared_columns=25, mismatches=0, nulls={}, ranges={}, gaps={})
    for col, metric in VERTIV.items():
        frame = read_metric(raw, 'vertiv_pub', metric, sources)
        frame = frame.loc[(frame.timestamp >= start) & (frame.timestamp < stop), ['timestamp', 'device', 'value']]
        frame = clean(frame, ['timestamp', 'device']).set_index(['timestamp', 'device'])
        union = frame.index if union is None else union.union(frame.index)
        values = frame.value.reindex(index).astype('float32').to_numpy()
        assert np.array_equal(values, cooling[col].to_numpy(), equal_nan=True), f'Cooling mismatch: {col}'
        info['nulls'][col] = int(cooling[col].isna().sum())
        info['ranges'][col] = [None, None] if cooling[col].isna().all() else [float(cooling[col].min()), float(cooling[col].max())]
    assert union.sort_values().equals(index), 'Cooling keys differ from raw union'
    for device, group in cooling.groupby('device'):
        info['gaps'][device] = float(group.timestamp.sort_values().diff().dt.total_seconds().max())
    cooling_start = cooling.timestamp.min()
    del cooling
    facility = pq.ParquetFile(folder/f'facility_power_{suffix}.parquet').read().to_pandas()
    grid = pd.date_range(start, stop, freq='min', inclusive='left')
    assert pd.DatetimeIndex(facility.timestamp).equals(grid), 'Facility calendar grid mismatch'
    finfo = dict(rows=len(facility), compared_columns=7, mismatches=0, nulls={}, source_samples={})
    counter = {}
    for col, (metric, device, panel) in FACILITY.items():
        frame = read_metric(raw, 'logics_pub', metric, sources)
        frame = frame.loc[(frame.timestamp >= start) & (frame.timestamp < stop) & (frame.device == device) & (frame.panel == panel), ['timestamp', 'value']]
        frame = clean(frame, ['timestamp']).sort_values('timestamp')
        series = frame.groupby(frame.timestamp.dt.floor('min')).value.mean().reindex(grid)
        # Implement the two-bin holding rule explicitly, not by calling the builder.
        values = series.to_numpy().copy()
        last = np.nan
        age = 3
        for i, value in enumerate(values):
            if np.isfinite(value):
                last, age = value, 0
            else:
                age += 1
                if age <= 2:
                    values[i] = last
        assert np.array_equal(values.astype('float32'), facility[col].to_numpy(), equal_nan=True), f'Facility mismatch: {col}'
        finfo['nulls'][col] = int(facility[col].isna().sum())
        finfo['source_samples'][col] = len(frame)
        if metric == 'Mwh':
            counter['delta'] = float(frame.value.iloc[-1]-frame.value.iloc[0])
            counter['hours'] = (frame.timestamp.iloc[-1]-frame.timestamp.iloc[0]).total_seconds()/3600
        if metric == 'Mw':
            counter['mean_mw'] = float(frame.value.mean())
    finfo['counter_scale_diagnostic'] = counter | dict(ratio=counter['mean_mw']/(counter['delta']/counter['hours']))
    finfo['zero_cooling_positive_it_minutes'] = int(((facility.cdz_power_kw == 0) & (facility.it_power_kw > 0)).sum())
    return cooling_start, info, finfo


def aggregate_grid(pair, nodes, first, stop):
    values = pair[:, nodes, first:stop]
    present = (values != ABSENT).any(axis=(0, 1))
    complete = ((values != ABSENT) & (values != NULL)).all(axis=(0, 1))
    sums = np.where((values == ABSENT) | (values == NULL), 0, values).sum(axis=(0, 1), dtype=np.int64)
    return sums[present], ~complete[present], int((~present).sum())


def power(raw, file, jobs, start, stop, sources):
    first_epoch = int(start.timestamp())//20
    slots = int((stop-start).total_seconds())//20
    starts = jobs.start_time.astype('int64').to_numpy()  # unit is normalized below
    starts = jobs.start_time.dt.as_unit('s').astype('int64').to_numpy()
    ends = jobs.end_time.dt.as_unit('s').astype('int64').to_numpy()
    first = (starts+19)//20-first_epoch
    last = np.minimum(ends, int(stop.timestamp())-1)//20-first_epoch+1
    report = {}
    for col, metrics in POWER.items():
        print(f'{raw.name}: scanning all raw {metrics} and comparing every {col} element', flush=True)
        pair = np.full((2, 980, slots), ABSENT, dtype=np.int32)
        detail = dict(compared_jobs=0, compared_elements=0, mismatching_jobs=0, null_elements=0,
                      empty_lists=0, unobserved_slots=0, raw_rows=0, duplicate_raw_keys=0,
                      negative_raw_values=0, wrong_grid_rows=0, out_of_month_raw_rows=0)
        for component, metric in enumerate(metrics):
            files = sorted((raw/f'plugin=ipmi_pub/metric={metric}').rglob('*.parquet'))
            assert files, f'Missing power metric: {metric}'
            grid = pair[component].reshape(-1)
            for path in files:
                key = str(path.relative_to(raw.parent))
                sources[key] = dict(bytes=path.stat().st_size, sha256=digest(path), rows=pq.ParquetFile(path).metadata.num_rows)
                for batch in pq.ParquetFile(path).iter_batches(batch_size=262144, columns=['timestamp', 'node', 'value'], use_threads=False):
                    t = pa.Table.from_batches([batch])
                    ns = pc.cast(pc.cast(t['timestamp'], pa.timestamp('ns', tz='UTC')), pa.int64()).to_numpy()
                    node = pc.cast(t['node'], pa.int32()).to_numpy()
                    val = pc.fill_null(t['value'], NULL).to_numpy()
                    detail['raw_rows'] += len(t)
                    valid = (ns >= start.value) & (ns < stop.value)
                    detail['out_of_month_raw_rows'] += int((~valid).sum())
                    ns, node, val = ns[valid], node[valid], val[valid]
                    off_grid = ns % 20_000_000_000 != 0
                    detail['wrong_grid_rows'] += int(off_grid.sum())
                    assert not off_grid.any(), 'Unaligned power timestamps'
                    assert ((node >= 0) & (node < 980)).all(), 'Unexpected power node ID'
                    assert ((val >= np.iinfo(np.int32).min) & (val <= np.iinfo(np.int32).max)).all()
                    detail['negative_raw_values'] += int(((val < 0) & (val != NULL)).sum())
                    ids = node.astype(np.int64)*slots + ns//20_000_000_000-first_epoch
                    if len(ids) > 1 and not (np.diff(ids) > 0).all():
                        order = np.argsort(ids, kind='stable')
                        ids, val = ids[order], val[order]
                        duplicate = np.r_[False, np.diff(ids) == 0]
                        assert not np.any(duplicate & (val != np.r_[val[:1], val[:-1]])), 'Conflicting same-batch raw keys'
                        detail['duplicate_raw_keys'] += int(duplicate.sum())
                        ids, val = ids[~duplicate], val[~duplicate]
                    previous = grid[ids]
                    seen = previous != ABSENT
                    assert np.array_equal(previous[seen], val[seen]), 'Conflicting raw keys across batches'
                    detail['duplicate_raw_keys'] += int(seen.sum())
                    grid[ids] = val
        offset = 0
        for batch in file.iter_batches(batch_size=512, columns=[col], use_threads=False):
            actual = batch.column(0)
            for j in range(len(actual)):
                i = offset+j
                values, missing, absent = aggregate_grid(pair, list(jobs.nodes.iloc[i]), int(first[i]), int(last[i]))
                expected = pa.array(values, mask=missing, type=pa.int64())
                assert actual[j].is_valid, f'Unexpected null power list: {col} job {jobs.job_id.iloc[i]}'
                assert actual[j].values.equals(expected), f'Power mismatch: {col} job {jobs.job_id.iloc[i]}'
                detail['compared_jobs'] += 1
                detail['compared_elements'] += len(values)
                detail['null_elements'] += int(missing.sum())
                detail['empty_lists'] += int(len(values) == 0)
                detail['unobserved_slots'] += absent
            offset += len(actual)
        assert offset == len(jobs)
        report[col] = detail
        del pair, grid
        gc.collect()
        print(f'{raw.name}: {col} PASS, {detail["compared_elements"]:,} elements', flush=True)
    return report


def self_check():
    pair = np.full((2, 2, 4), ABSENT, dtype=np.int32)
    pair[:, :, 0] = [[10, 20], [30, 40]]
    pair[0, 0, 1] = 5
    pair[:, :, 3] = [[1, NULL], [3, 4]]
    values, missing, absent = aggregate_grid(pair, [0, 1], 0, 4)
    assert values.tolist() == [100, 5, 8] and missing.tolist() == [False, True, True] and absent == 1
    assert walltime('1-01:02:03') == 1503 and walltime('00:00:01') == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'results/dataset-verification.json')
    args = parser.parse_args()
    self_check()
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), auditor_sha256=digest(Path(__file__)),
                  source_root=str(args.source), scope='Full raw reconstruction comparison; no training, no source/table edits',
                  months={}, source_files={}, status='running')
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    start_clock = time.monotonic()
    save()
    try:
        all_ids = []
        for suffix in ['21_05', '21_06', '21_07']:
            print(f'Verifying {suffix}', flush=True)
            raw = args.source/f'year_month={suffix.replace("_", "-")}'
            folder = ROOT/'data/processed'/suffix
            start = pd.Timestamp(f'2021-{suffix[-2:]}-01', tz='UTC')
            stop = start+pd.offsets.MonthBegin(1)
            month = dict(files={})
            report['months'][suffix] = month
            for path in sorted(folder.glob('*.parquet')):
                original = args.source/'output/m100_verified'/suffix/path.name
                sha = digest(path)
                file = pq.ParquetFile(path)
                info = dict(bytes=path.stat().st_size, rows=file.metadata.num_rows,
                            columns=len(file.schema_arrow), sha256=sha,
                            same_bytes_as_original_verified_output=sha == digest(original),
                            schema=str(file.schema_arrow))
                assert info['same_bytes_as_original_verified_output'], f'Copied file changed: {path}'
                month['files'][path.name] = info
            cooling_start, month['cooling'], month['facility'] = sensors(raw, folder, suffix, start, stop, report['source_files'])
            file = pq.ParquetFile(folder/f'jobs_pm100_{suffix}.parquet')
            table = file.read(columns=[c for c in file.schema_arrow.names if c not in POWER])
            jobs, month['jobs'] = job_metadata(raw, table, start, stop, cooling_start, report['source_files'])
            all_ids.extend(jobs.job_id.tolist())
            month['power'] = power(raw, file, jobs, start, stop, report['source_files'])
            month['status'] = 'pass'
            save()
            del table, jobs
            gc.collect()
        report['cross_month_duplicate_job_ids'] = len(all_ids)-len(set(all_ids))
        assert not report['cross_month_duplicate_job_ids']
        carbon_path = ROOT/'data/external/carbon_emissions_data_15m.csv'
        with carbon_path.open() as stream:
            rows = list(csv.DictReader(stream))
        times = pd.to_datetime([r['datetime'] for r in rows], utc=True)
        values = np.array([float(r['carbonIntensity']) for r in rows])
        assert ((np.diff(times.asi8) == 900_000_000_000).all() and np.isfinite(values).all() and (values >= 0).all())
        report['carbon'] = dict(rows=len(rows), zones=sorted({r['zone'] for r in rows}), start=str(times.min()),
                                end_exclusive=str(times.max()+pd.Timedelta(minutes=15)), sha256=digest(carbon_path),
                                same_bytes_as_original=digest(carbon_path) == digest(args.source/carbon_path.name),
                                july_rows=int((times >= pd.Timestamp('2021-07-01', tz='UTC')).sum()))
        report['status'] = 'pass'
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = repr(exc)
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic()-start_clock
        save()
    print(f'PASS. Evidence: {args.output}', flush=True)


if __name__ == '__main__':
    main()
