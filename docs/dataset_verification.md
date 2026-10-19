# M100 final table verification — 18 October 2026

## Verdict

All nine project tables correctly reproduce the documented transformations of the
local M100 raw files for May, June and July 2021. No mismatching values, duplicate
output job IDs, invalid allocation-node counts or corrupted project copies were
found. This is a conversion-consistency pass, not proof of complete historical
workload coverage, isolated job energy, or verified physical emissions.

Do not delete the only raw copies on the assumption that these tables retain
everything. They do not. Keep a compact raw subset or make an external backup
first. No training was started, and no datasets or checkpoints were changed or
deleted during this verification.

## Scope and measured evidence

Source: `/Users/ananth/Documents/Research Papers/Data centers/Datasets/M100 dataset/`.
Compared the actual `year_month=21-05`, `year_month=21-06` and
`year_month=21-07` inputs with the tables in the project's `data/processed/`.

| Month | Job rows | Cooling rows | Facility minute rows | Result |
| --- | ---: | ---: | ---: | --- |
| 2021-05 | 155,798 | 1,594,530 | 44,640 | PASS |
| 2021-06 | 241,750 | 1,546,750 | 43,200 | PASS |
| 2021-07 | 310,042 | 1,599,333 | 44,640 | PASS |

- All nine files are byte-identical, by SHA-256, to the corresponding original
  generated tables in `output/m100_verified/`. Rehashing after the audit also
  confirmed that none changed during verification.
- Jobs have 36 fields, cooling 27 and facility 8; names and types agree across
  all three months. All 33 non-power job fields were reconstructed from raw
  records and compared, including identities, UTC times, runtime, walltime,
  allocations, nullable requests, GPU derivation and rack mapping.
- Every cooling value/null was compared against raw observations on the exact
  `(timestamp, device)` union, without filling.
- All seven facility columns were independently recomputed from their specified
  raw meter/device/panel: within-minute means, at most two missing minute bins
  held forward, remaining gaps null. Calendar-minute keys match exactly.
- All **382,909,920 power-list elements**, including nulls and empty lists,
  matched an independent dense node/time reconstruction. This scanned
  **2,286,760,246 raw power rows** from six metrics per month. It did not call
  the original builder. No conflicting/duplicate raw power keys, negative raw
  power values, off-grid timestamps or out-of-month power rows were found.
- All 1,176 monthly raw Parquet files have readable footers. Full value
  verification covers the 114 source files used by the tables, not every unused
  Ganglia, temperature, weather or other telemetry column.
- No job IDs are duplicated across the three project job tables.

| Stored power-list elements compared | May | June | July |
| --- | ---: | ---: | ---: |
| Node | 48,879,486 | 37,849,109 | 40,909,580 |
| CPU | 48,880,170 | 37,849,110 | 40,906,745 |
| Memory | 48,879,860 | 37,849,093 | 40,906,767 |
| Value/length/null mismatches | 0 | 0 | 0 |

The standalone read-only verifier is `tests/verify_dataset.py`. It writes only a
small evidence JSON, never new tables or training outputs. The successful run
took 383.3 seconds. Evidence, input hashes and per-column counts are in
`results/dataset-verification.json` (Git-ignored; preserve this with your backup).
Auditor SHA-256 at execution:
`b485aa298679bd7cd8edc221f9f8a9099b22307a50720e8f78ef8a9683f95d48`.

Reproduce from the project directory with Python 3.12:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -B tests/verify_dataset.py --source '/Users/ananth/Documents/Research Papers/Data centers/Datasets/M100 dataset'
```

The verifier expects the original `output/m100_verified/` tables too, solely for
the copy-integrity comparison. Its numeric raw-data comparison uses the monthly
source partitions. It is not a training command.

## Limits that remain even though conversion passed

### Selection is not a complete arrival queue

The tables select valid positive-duration, nonempty-allocation jobs starting in
the target month, after the first cooling observation. They are not submission-
month tables, nor complete pending/running snapshots.

| Selection accounting | May | June | July |
| --- | ---: | ---: | ---: |
| Raw job records | 168,466 | 254,194 | 333,237 |
| Invalid duration/timestamps or empty allocation | 12,281 | 11,747 | 22,819 |
| Valid jobs starting before the month; excluded | 387 | 697 | 376 |
| Additional first-cooling cutoff exclusions | 0 | 0 | 0 |
| Selected jobs not in COMPLETED state | 47,557 | 20,132 | 20,385 |
| Selected records with reservation tags omitted by the schema | 238 | 964 | 173,541 |

An additional raw-boundary check found that 14 of June's excluded carry-in jobs
remain running beyond June 2 at 00:00 UTC. Occupancy must not automatically start
empty. None of these monthly raw partitions contains valid jobs ending after its
calendar month; later-month carry-in records must not be discarded if reconstructing
boundary-spanning work. Do not describe the selected tables as all May arrivals.

CPU/node request counts, allocation GPUs, memory and sharing flags are null in
all three outputs because the required source observations are absent. Retaining
nulls is correct; interpreting them as zero, exclusive allocation or verified
requests is not. GPU request totals are derived from per-node requests and actual
allocated node counts where explicit request counts are unavailable.

### Power values are correct, but the layout loses timing information

Published IPMI documentation confirms watts and 20-second sampling. Node power
is the sum of `ps0_input_power` and `ps1_input_power` across allocated nodes;
CPU and memory use their respective two socket metrics. CPU/memory must not be
added again to node PSU-input power.

An observed slot missing any allocated node/component becomes a null element.
A completely unobserved slot is omitted. The variable-length lists contain no
timestamps, so `list index * 20 seconds` is not generally an exact time axis.

| Node-power limitation | May | June | July |
| --- | ---: | ---: | ---: |
| Null elements from incomplete observed slots | 203,137 | 107,865 | 126,366 |
| Entirely unobserved job/20-second slots omitted | 556,523 | 692,572 | 949,413 |
| Jobs with empty node-power lists | 30,486 | 67,778 | 47,055 |
| Profiles accepted by the current loader | 111,759 | 162,118 | 250,449 |
| Profiles requiring estimated power | 44,039 | 79,632 | 59,593 |

The last two rows were checked separately by running `derive_profile` over every
stored node-power list, before the training loader's PREEMPTED-job exclusion.
Accepted profiles can still interpolate up to 10% non-finite samples; they are
not necessarily fully measured energy traces. Many short jobs legitimately have
no possible sampling instant.

An independent half-open interval sweep over allocated nodes also found
overlapping historical jobs on **930 / 928 / 888 nodes** in May / June / July.
For example, May jobs 5131312 and 5604356 overlap on node 53 for 37,532 seconds.
Thus these are allocated-node measurements, not isolated per-job measurements.
Summing their historical job energies can double-count shared-node consumption.
The current exclusive-node scheduling simulator is an adaptation, not exact
historical hardware attribution. Absolute physical emissions remain unverified.

### Facility and cooling retain genuine source gaps

Facility `total_facility_mw` is null for 36,266 / 34,944 / 36,113 minute bins.
Its source is sparse, approximately 15-minute data; the bounded holding rule
does not invent full minute coverage. The broader `cabina-misure/b-c` meter is
not an M100-only IT total.

The raw `Mwh` counter and `Mw` measurements retain the previously identified
approximately 1,000-fold scale discrepancy: diagnostic ratios are
**1000.086 / 1000.550 / 999.962**. These compare average observed power with
counter-derived average power; they are not exact integration or proof of a
particular corrected unit. No rescaling was applied. Counter differences must
not be treated as verified MWh until this is resolved.

Cooling has all-null columns and real gaps. The largest timestamp gaps are
798 / 8,880 / 4,020 seconds. Three fields are entirely null in every month:
actual return-humidity setpoint and external sensor B temperature/humidity.
They must not be presented as observed zero-valued inputs.

### Carbon is separate from M100

The local carbon CSV matches the original copy byte-for-byte. It contains 8,736
finite, nonnegative IT-NO observations on a continuous UTC 15-minute grid from
April 1 through June 30, ending exclusively July 1 at 00:00 UTC.

May has all 2,976 expected records; June all 2,880; **July has zero**. Its metadata
marks lifecycle factors, flow tracing enabled and `isEstimated=False`. This
verification checks the local series and metadata, not the vendor's underlying
carbon calculations. July carbon experiments require July carbon data first.

## What to retain before deleting large folders

The three raw monthly folders occupy 40,652,393,934 bytes (37.86 GiB). The nine
processed tables total about 359 MiB and remain independent of the original
folder paths for normal project loading. However, they cannot recover raw
power timestamps, omitted job fields, excluded jobs or unused telemetry.

Preferred: move the complete raw folders to an external drive or other verified
backup, then remove only local duplicates. This preserves future thermal and
other research options.

For a compact local subset sufficient to reproduce the existing tables, retain
these paths **inside each of the three `year_month=21-*` folders**:

```text
plugin=job_table/                 Full raw job metadata, including omitted fields
plugin=vertiv_pub/                All 25 cooling metrics
plugin=logics_pub/                Facility meters and scope/quality diagnostics
plugin=ipmi_pub/
  metric=ps0_input_power/
  metric=ps1_input_power/
  metric=p0_power/
  metric=p1_power/
  metric=p0_mem_power/
  metric=p1_mem_power/
```

This subset totals **1,658,809,610 bytes (1.55 GiB)**, already present in the raw
folders; it need not be duplicated on this nearly full disk. Keeping weather
too adds only about 0.5 MB and is useful for future work. Preserve the builder,
its tests, source documentation, existing build/audit reports, this report,
the evidence JSON, processed project tables and carbon CSV as well.

This subset does **not** preserve chip temperatures, most Ganglia signals, PLC
water/flow signals or every future modeling option; back those up externally.
Deleting the entire raw folders without a backup/subset would require a later
redownload to recover this information. The existing `10127767.zip` contains
only `job_table.parquet`; it is not a backup of these three monthly raw folders.

## References and scope of provenance

- [M100 paper](https://doi.org/10.1038/s41597-023-02174-3): source dataset structure and processing context.
- [Official M100 IPMI documentation](https://gitlab.com/ecs-lab/exadata/-/raw/main/documentation/plugins/ipmi.md): metric units and cadence.
- [Official job-table documentation](https://gitlab.com/ecs-lab/exadata/-/raw/main/documentation/plugins/job_table.md): job/request/allocation field meanings.
- [Official Logics documentation](https://gitlab.com/ecs-lab/exadata/-/raw/main/documentation/plugins/logics.md): meter units and scope labels.
- [Official rack mapping](https://gitlab.com/ecs-lab/exadata/-/raw/main/documentation/racks_spatial_distribution.md): confirms `node_id // 20` for IDs 0–979.
- [Zenodo January–June 2021 source record](https://zenodo.org/records/7589131).

This audit establishes consistency with the local extracted raw files and the
published mappings. It did not download the original tarballs or verify their
archive checksums against Zenodo, and does not certify sensor calibration.

## Project-table SHA-256 fingerprints

```text
21_05/cooling_vertiv_21_05.parquet   3f2d717999fa2725715536d30be2e3a431ee1c8026959eb594a4b1a03641f480
21_05/facility_power_21_05.parquet   de0321e20473f7911826dea0c710422a22af0e2fce24a460f25f36ec86c15782
21_05/jobs_pm100_21_05.parquet       f2f8cfb5285dce8517907179adbfa239036db8c6770a1a6dae3568b816a2d42c
21_06/cooling_vertiv_21_06.parquet   ef45f6e9761c6748d5f623f710da0dfa8ce379e0736d4ba6a5f968caf0b5b3f9
21_06/facility_power_21_06.parquet   ee3388a2f9a8b1c5968320477ccd39a5d4b957d2a2d39cdf0abec23a600aea93
21_06/jobs_pm100_21_06.parquet       a9fe0ea70aedbc70e307e80f54c8195f72e0122c4e2aef73fe9cef476b5641fe
21_07/cooling_vertiv_21_07.parquet   7f9454f9625c72ca13f30732ebb13fe6b26073549825fd2308faeb0f109a9431
21_07/facility_power_21_07.parquet   3775ab7a3326f586e826b18824a71cbde2ebdb2f8195631e55a23d61dca69133
21_07/jobs_pm100_21_07.parquet       19c83d38c5d5f206e562e59b2add1b67535dc5b4d8da5e30390287d100249eaf
```
