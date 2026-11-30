> **Historical preparation package:** Final evaluation completed on November 29, 2026. See [verified final results](../final_evaluation/results_summary.md) and [completion receipt](../final_evaluation/completion.json). The frozen configuration, evidence files and readiness snapshot below are preserved unchanged as pre-test records. Do not execute this run again.

# Fixed 200k G1 final preparation

This is the primary fixed-cohort experiment, separate from the 20k pilot and the full-development queue. The saved package contains exactly 200,000 unique eligible development targets. Applying the original final label cutoff leaves **199,983 training rows**; 17 departures are not observed before October 31, 2025 at 00:00 UTC. No full-development fitting is substituted.

The held-out period is **[2025-11-02 00:00 UTC, 2026-01-02 00:00 UTC)**. Eligibility requires actual departure strictly after scheduled departure minus one hour, shared by both checkpoints. The eligible test count remains unknown. Team final-model freeze approval and authorization to access the reserved holdout are outstanding. The approval template is deliberately unapproved.

The positive class is `LATE=1` for departure delay at least 15 minutes; class 0 is delay below 15 minutes. The frozen classification threshold is 0.5. ROC-AUC and average precision use continuous probabilities; no calibrator or test-informed threshold selection is introduced.

## Verification

- `verification.json` binds the package hashes, cohort, 240 validation rows and 240 saved prediction exports. `validation_prediction_index.csv` records every saved export's identity and digest. All saved probabilities reproduce the published ROC-AUC and average precision to absolute tolerance 1e-12.
- `validation/` is independently regenerated from saved classical and boosting outputs. Means and population standard deviations use four monthly folds and three seeds. `validation_table.tex` is generated from that verified CSV; it contains development validation values only.
- `frozen_config.json` binds both checkpoint inputs, the 200k cohort, final fitting identities, all ten selected configurations, the matched 90% PCA forest control, seed 42, package versions, thread limits and the training-only boosting-round procedure.
- `october_comparison.csv` compares every primary model/checkpoint against saved October seed-42 full-fold exports: exact IDs/labels, probability tolerances `atol=1e-10, rtol=1e-8`, and metric absolute tolerance 1e-10. `october_run.json` and `october_fit_receipts.json` preserve the execution identity.
- `capacity_summary.csv`, `capacity_run.json` and `capacity_fit_receipts.json` record refits on all 199,983 intended fitting rows, scoring the development-only September/October workload. This is a refit-capacity rehearsal, not a measurement of the unknown test population. The per-fit timing and process peak memory are recorded.
- `boosting_rounds.csv` records the October and capacity outcomes of the unchanged training-only round selector. At final refit it selects from 10, 30 and 60 rounds on trailing development days, with the existing chronological gap, then refits all eligible development rows. No test labels enter selection.
- `history_replay.json` recomputes G1 for all 200k targets at both checkpoints using the complete hash-pinned development event history. Gap correctness is covered by the synthetic regression suite. The full history file is used only for event lookup.
- `final_output_inventory.json` inventories the primary and saved-benchmark checkouts without reading holdout records. `test_suite.log` records regression results. `execution_source_review.diff` records source/tests/tool differences from the benchmark revision.
- `freeze_readiness.json` hashes the completed evidence. It does not grant team approval.

## Reproduce the development checks

Use Python 3.12 with the frozen package versions. The saved selected exports must be available in the benchmark checkout; do not regenerate them merely to repair a missing summary. Choose new output folders for every rehearsal. The original saved exports and published results are preserved.

```sh
python -m data.backup_200k.verify
python -m tools.prepare_200k_final --benchmark /path/to/backup_200k_g1 \
  --output /path/to/new-preparation
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m src.final_run --manifest data/backup_200k/manifest_G1.json \
  --config /path/to/new-preparation/frozen_config.json \
  --rehearsal-output data/processed/new-october-rehearsal
python -m tools.prepare_200k_final --benchmark /path/to/backup_200k_g1 \
  --compare-rehearsal data/processed/new-october-rehearsal \
  --output /path/to/new-preparation/october_comparison.csv
python -m src.final_run --manifest data/backup_200k/manifest_G1.json \
  --config /path/to/new-preparation/frozen_config.json --capacity-rehearsal \
  --rehearsal-output data/processed/new-capacity-rehearsal
```

The prepared execution revision is **a165c27d043eb8c9690d0e53a500d00010756e0a**. Its model recipes and fitting behavior match the saved experiment; the changes add gap context, input guards, durable fit receipts and explicit round-selection outcomes. The old reproduction shell script remains pinned to the original training revision and is not a final execution driver. The full-development `tools.freeze_audit validation` gate is intentionally unchanged; this package uses the separately verified subset path.

The configuration SHA-256 is **76e0ea7c9919efae938c1ddcbecd94c4c5ae13c671aebd603a51ce68e7f88ad4**. Approval must bind this exact file and the execution revision, rather than the latest reporting-branch HEAD.

## Final execution: prepared, not executed

Before running, the team must approve the exact configuration SHA-256 and execution revision in `signoff.template.json`, with a named approver and UTC timestamp, and explicitly authorize reserved holdout access. Save that approval separately; do not relabel the unapproved template as a sign-off. Until then, do not download/open reserved November/December records or run the final driver.

From the reporting checkout, after approval, use a **new clean detached worktree**. `REPORTING_REPO`, `EXECUTION_DIR` and `SIGNOFF_JSON` below are operator-supplied absolute paths; the history file must hash to `3d406cd1331509abcec7bfa35c5ff142b3fe3075d30c3833709b5fec826622ba`.

```sh
git -C "$REPORTING_REPO" worktree add --detach "$EXECUTION_DIR" \
  a165c27d043eb8c9690d0e53a500d00010756e0a
cd "$EXECUTION_DIR"
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$REPORTING_REPO/.venv/bin/python" -m tools.execute_200k_final \
  --preparation "$REPORTING_REPO/results/g1_200k/final_preparation" \
  --signoff "$SIGNOFF_JSON" \
  --history-development "$REPORTING_REPO/data/processed/flights_development_phase_b.parquet"
```

The driver verifies approval, clean execution revision, frozen package versions, evidence hashes and full-history release hash before reserved-data access. It fetches only the required October–December archives and airport reference, applies the existing cleaner, partitions by reconstructed UTC, and supplies gap context plus full development history to G1. It fits only the fixed cohort's eligible members and scores all eligible holdout targets, writing 20 prediction Parquets, `execution.json`, durable per-fit receipts and `run.json` under `data/processed/final_once`. It then independently rebuilds metrics into `results/g1_200k/final_scores_rebuilt.csv`.

Any existing final input, manifest or scoring directory stops the driver. Preserve partial outputs and logs. Complete predictions may support metric reconstruction after receipt reconciliation; a missing summary never authorizes refitting completed predictions. A missing-only continuation driver is not implemented, so partial prediction completion requires the runbook's adjudication rather than restarting all models.

After authorized execution, publish the rebuilt test scores beside validation mean ± population standard deviation, exact eligible test N and the recorded 199,983 fitting rows; update the run log/report from those verified files. No such test values are supplied by this preparation package.
