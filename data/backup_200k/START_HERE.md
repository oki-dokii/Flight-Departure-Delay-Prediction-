# Flight delay backup benchmark

Use this package for the 200,000-flight G1 backup at six hours and one hour. It already contains the paired inputs, so the full BTS releases are unnecessary for training. The main Mac is running a different, full-development experiment.

## Setup

Use Linux, WSL2 or macOS with Python 3.12. On macOS, LightGBM may require the OpenMP runtime (libomp). Clone the repository, then extract the ZIP **into the repository root**. The ZIP contains paths starting with data/backup_200k.

```sh
git clone https://github.com/oki-dokii/Flight-Departure-Delay-Prediction-.git flight-backup
cd flight-backup
git checkout --detach c54898849d3e5fc089be843a16095ba7c9f9b8e4
unzip /path/to/flight-backup-200k.zip
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-boosting.txt matplotlib==3.10.3
python -m data.backup_200k.verify
```

## Run

From the repository root in the activated environment, run these stages in order. Keep the computer awake and store outputs on a persistent disk. Each stage also writes a log. Keep the same FOREST_JOBS setting for any retry. The stock classical runner caches some tuning candidates; an interrupted stage can repeat selected refits.

```sh
bash data/backup_200k/run.sh classical
bash data/backup_200k/run.sh boosting
```

Return the entire data/processed/backup_200k_g1 directory, including manifests and predictions, plus the machine specs. The results subdirectory contains the merged validation table. The existing runner calls explicit subsets “pilot”; use the report label **200,000-flight backup development validation**. Keep the 20,000-flight pilot and the full-development run in their own tables. Final selection and holdout scoring belong to P1.

## Cohort

We drew exactly 200,000 distinct eligible development flights without replacement. Each UTC calendar month received a proportional quota by largest remainder, with chronological order breaking ties. NumPy seed 42 chose rows within each month from the hash-pinned development source. Selection uses scheduled month and the shared checkpoint eligibility rule. It does not stratify by the delay label. Both checkpoints and every model share the same target IDs. Features are slices of the original released matrices, so the congestion history remains intact. The original forward-validation windows, fold buffers and three training seeds still apply.

sampling.json records exact monthly counts and full input hashes. SHA256SUMS verifies the packaged inputs. To regenerate, use build_subset.py from the repository root with the full released development-data checkout as its positional argument. This backup contains development rows only.

## Primary final evaluation

The November 29 request selects this existing cohort for the primary final experiment. Its original final eligibility cutoff leaves 199,983 fitting rows. Follow `results/g1_200k/final_preparation/README.md` for the verified configuration and development rehearsals. The reproduction commands above remain pinned to the original benchmark revision; use the separately reviewed execution revision for gap-aware final preparation. Team final-model freeze approval must be recorded before reserved holdout access. Do not substitute full-development training or rerun completed final predictions after a partial run.
