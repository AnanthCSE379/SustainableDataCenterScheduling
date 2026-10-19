"""Small raw-table fixture checks May-only fitting and the new carbon contract."""
from datetime import datetime, timezone, timedelta
import pickle
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from src.data import prepare


def test_raw_preparation_fits_only_may_power_and_supplies_known_length(tmp_path):
    folder=tmp_path/'data/processed/21_05';folder.mkdir(parents=True)
    may=datetime(2021,5,1,tzinfo=timezone.utc)
    june=datetime(2021,6,1,tzinfo=timezone.utc)
    rows=[]
    for i in range(123):
        start=(may if i<120 else june)+timedelta(seconds=i*80)
        rows.append(dict(job_id=i,submit_time=start,start_time=start,end_time=start+timedelta(seconds=60),
                         run_time=60,time_limit=10,num_nodes_alloc=1,num_cores_alloc=4,num_gpus_req=4,
                         nodes=[10],job_state='COMPLETED',
                         node_power_consumption=[1000. if i<120 else 1.e9]*4))
    pq.write_table(pa.Table.from_pylist(rows),folder/'jobs_fixture.parquet')
    external=tmp_path/'data/external';external.mkdir(parents=True)
    (external/'carbon_emissions_data_15m.csv').write_text(
        'zone,datetime,carbonIntensity\nIT-NO,2021-05-01T00:00:00Z,100\nIT-NO,2021-05-01T00:05:00Z,200\n')
    bundle=prepare(tmp_path)
    assert bundle['manifest']['fitting_jobs']==120
    assert bundle['carbon'].step==300
    assert len(bundle['manifest']['files'])==2
    assert all(j.request.predicted_runtime==j.outcome.runtime for j in bundle['jobs'])
    # June's 1e9-W examples cannot move the constant 1000-W May prediction.
    assert all(np.isclose(j.request.predicted_power_w,1000) for j in bundle['jobs'])
    with (tmp_path/'models/trained/selection_vc_power.pkl').open('rb') as handle:models=pickle.load(handle)
    assert 'runtime' not in models and 'power' in models
    assert prepare(tmp_path)['manifest']==bundle['manifest']
