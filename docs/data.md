# Data: what is stored and what it means

## Inputs used by the current implementation

- `data/processed/21_05/jobs_pm100_21_05.parquet`
- `data/processed/21_06/jobs_pm100_21_06.parquet`
- `data/processed/21_07/jobs_pm100_21_07.parquet`
- `data/external/carbon_emissions_data_15m.csv`

The carbon filename is historical: the current series has **35,136 five-minute
bins**, from April 1 through July 31, 2021. Values are gCO2eq/kWh; timestamps are
UTC. The loader verifies actual cadence instead of trusting the name.

Each job table has 36 fields. The simulator does not pass all of them to the
policy. [The code guide](code_guide.md) maps the fields actually used, the stored
Request/Outcome records, units and the 28-value observation.

The tables are execution-month extracts, not complete submission logs. Combining
them and selecting by submission avoids treating each file as a full arrival
month, but cannot recover jobs missing from the supplied extracts.

## Historical table verification

The October 18 full raw/table audit reported exact agreement with the documented
conversion for all nine job/cooling/facility tables:

| Month | Job rows | Cooling rows | Facility-minute rows |
|---|---:|---:|---:|
| May 2021 | 155,798 | 1,594,530 | 44,640 |
| June 2021 | 241,750 | 1,546,750 | 43,200 |
| July 2021 | 310,042 | 1,599,333 | 44,640 |

That audit compared every retained power-list element and reconstructed metadata
from the original raw source. It was a conversion-consistency check, not proof
of complete historical workload or isolated per-job power. It has **not** been
rerun during the file cleanup. The detailed report/verifier is recoverable from
`results/archive/structure-cleanup-20261025.tar.gz`; earlier evidence stays in
`results/`. No source data was deleted or rewritten.

## Training boundary

Selection power fitting and reward calibration use eligible May data ending
strictly before May 22. Final power fitting uses May outcomes ending before
June 1; the reward scale stays frozen. June/July can exist in the shared cache
without entering those fits. Actual preparation code enforces the date masks.

June was already inspected during earlier experiments and is development data,
not an untouched test set. July is not part of the current training pipeline.

## Important limitations

- Node-total power is provisional job power; shared-node attribution and sample
  alignment are not fully established. CPU/memory power is not added to totals.
- Missing/invalid power profiles use a May-fitted estimate and are labeled
  separately. That does not turn them into measurements.
- Positive consistent GPU requests are used directly. Missing/zero requests use
  flagged allocated-node proxies; historical allocation is not proof of request.
- Recorded runtime is assumed known for the reference simulator, not predicted.
- Original placement is retained for warm work and historical comparison, not
  imposed on newly routed jobs.
- Synthetic VC carbon multipliers are not measured physical node differences.

Keep the only raw source copies backed up. Processed tables do not retain every
original field/observation. This cleanup does not authorize deleting raw archives.

## Generated files

`results/cache/selection_vc_v3.pkl` and `final_vc_v3.pkl` contain prepared records
and existing power estimates. The data-cache version is independent of model
protocol v4. Do not rebuild or duplicate caches merely because tests were moved.

`data/`, `models/` and `results/` remain Git-ignored. Only source, configuration,
the focused tests and current explanatory documents belong in version control.
