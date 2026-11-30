# Final G1 test run log

**Current status: final evaluation completed on November 29, 2026. All 20 predictions verified; eligible test N=1,115,430; training N=199,983.** Historical preparation entries below are preserved.

**Status on November 26, 2026: awaiting freeze.** This entry documents preparation only.

| Record before test access | Value |
|---|---|
| Frozen execution revision and audit-tool revision | Pending |
| Confirmed development boundary, test interval and eligibility rule | P1 accepted the existing UTC boundary on November 26. See below. |
| Manifest, matrix, development, holdout and configuration hashes | Pending |
| Rehearsal evidence, capacity result and team approval | Pending |
| Environment, operator and authorized start time | Pending |

### Development preparation on November 26

The running classical experiment records G1, full-fold mode, Python 3.12.13 and training revision `4780bd7c656e486e4710066c89c7601de3d15b7b`. Its development digest and both checkpoint digests match the published SHA-256 lists. The on-disk G1 manifest hashes to `4327e89b7969930603b714eae3079620ba770506191624fc8230e272614a87b8`. The experiment identifier is `80af11b9b78fe22649873e4bdcf782f6cbe4c6956e85d73242df162e5560da0a`. The saved cutoff replay covers 5,749,041 development flights at each checkpoint.

The existing split excludes scheduled and observed departures at or after October 31, 2025 at 00:00 UTC from final training. The test starts November 2 at 00:00 UTC after a 48-hour gap. On November 26, P1 accepted the existing split for this submission. October 30 is the last included UTC day. Test eligibility uses scheduled time before January 2, 2026 at 00:00 UTC and actual departure strictly after the one-hour checkpoint. Final recipes, capacity, authorization and test access remain pending.

The predeclared DST rule excludes ambiguous or nonexistent origin-local scheduled times. A synthetic fall-back fixture exercises the rule. The 200,000-flight validation handoff has been published separately; sampling approval and final freeze are pending.

### Proposed execution pending sampling approval

If the sampling design is accepted, refit on eligible members of the fixed 200,000-flight development cohort and score the entire eligible November–December holdout once at both checkpoints. Keep the original cutoff on observed training labels and use full available history for congestion. If a continuous cohort is required, revise and validate the protocol before test access. Use the sampled development metadata and the G1 manifest identified in `results/g1_200k/classical_experiment.json`. Record the actual eligible refit count, the rehearsal and the freeze revision before proceeding.

After execution, record exit status, finish time, eligible N, 20 prediction hashes, rebuilt-score comparison and final table location.

For every interruption, append the timestamp, failing stage, exit status, snapshot path and checksum-manifest digest, artifact inventory, whether any test outputs were viewed, missing or disputed model/checkpoint keys, adjudication and authorizer, unchanged execution identity, recovered files and hashes, and the publication disclosure. Preserve earlier entries.

### November 29: fixed-200k preparation and development-only rehearsals

The execution request explicitly selects the existing fixed 200,000-flight cohort. This resolves the experiment choice without substituting full-development fitting; it does not supply the separately required team final-model freeze approval. Both the primary checkout and the saved-benchmark checkout were inventoried before preparation. No `final_once` directory, final receipt or partial final prediction export was found. Existing benchmark outputs remain untouched.

| Frozen preparation identity | Verified value |
|---|---|
| Benchmark training revision | `c54898849d3e5fc089be843a16095ba7c9f9b8e4` |
| Reviewed execution and metric-rebuild revision | `a165c27d043eb8c9690d0e53a500d00010756e0a` |
| Primary G1 manifest SHA-256 | `c62aca9a2592617c12eb1d009dae22bf6d798544503db458e8d1fedc932966fd` |
| Sampled development SHA-256 | `b98a0a3492a7037c23959ba55f60b3b06f230a0c6b1eada2749ba5782b2f39b0` |
| 360-minute G1 matrix SHA-256 | `e59bd1b569442e63b82cc9131edcebe98762ef72e9f0b23c4743642f8486f0b0` |
| 60-minute G1 matrix SHA-256 | `dfe77ce85045f597bf6b63202954a947130a26027d9f395c4919ccdb3c1feec4` |
| Frozen configuration SHA-256 | `76e0ea7c9919efae938c1ddcbecd94c4c5ae13c671aebd603a51ce68e7f88ad4` |
| Final seed and classification threshold | 42; 0.5; `LATE=1` means departure delay >=15 minutes |
| Cohort / intended final fitting count | 200,000 / 199,983; 17 observed departures miss the original final label cutoff |
| Final fitting ID digest | `3f97673a54a515076a7f53c400c6a10ed65c6f1755b649e085eeac766f2e7cc6` |
| Full development event-history SHA-256 | `3d406cd1331509abcec7bfa35c5ff142b3fe3075d30c3833709b5fec826622ba` |
| Fixed test window | [2025-11-02 00:00 UTC, 2026-01-02 00:00 UTC) |
| Eligible test count / test predictions / test metrics | Unknown / none / not computed |
| Outstanding authorization | Recorded team final-model freeze approval and explicit reserved-data access authorization |

All nine package hashes, the 240 expected primary validation keys and all 240 saved prediction exports passed verification. Their IDs, labels, UTC days, recipes, model/checkpoint/fold/seed identities and reproduced AP/ROC-AUC match the published experiment; metrics use absolute tolerance 1e-12. The ten primary configurations preserve the selected random-forest PCA pair and its exact matched control. Seven core model/training/evaluation/split source modules have unchanged hashes relative to the benchmark revision. Other execution changes are recorded in the source-review diff.

The October rehearsal used `full_fold`, seed 42, 179,007 training rows and 20,353 validation rows, matching the saved selected exports. All 20 combinations passed exact ID/label comparison, probability tolerances `atol=1e-10, rtol=1e-8`, and metric absolute tolerance 1e-10. Actual maximum probability difference was 1.11e-16.

Capacity rehearsal fitted all 20 combinations on exactly 199,983 eligible development members and scored 39,831 September/October development targets. It completed successfully, with about 660 MiB maximum process peak memory and 1,114.1 summed fit-and-score seconds on the eight-core, 8 GiB Mac. This tests intended refit size; it does not claim the unknown holdout scoring population was rehearsed. Each of the ten boosting checkpoint fits selected 60 rounds from [10,30,60] under the original training-only chronological procedure. The final-refit selection boundary was October 17, with 189,735 inner training rows, 9,563 trailing-development validation rows and the existing one-day gap. Per-fit receipts retain trial scores and member hashes.

The G1 replay recomputed all 12 predictors at both checkpoints for all 200,000 fixed targets against 5,749,041 full development history records. Both horizons had zero mismatched targets, and source metadata/labels matched the frozen cohort. All 88 tests passed, including synthetic gap/boundary/identity regressions, cohort guards, round-selection receipts and publication-gate tests.

The complete evidence and prepared command are in `results/g1_200k/final_preparation/README.md`. The configuration is external to a clean detached execution checkout, avoiding a self-referential Git hash. Later reporting commits do not replace the reviewed execution SHA. The old benchmark reproduction guard is retained; the full-development validation gate remains unchanged. The final driver refuses unapproved sign-off, stale inputs, a different execution revision or existing final outputs. It records durable per-fit receipts and independently rebuilds metrics after one authorized run. A missing-only continuation driver is not implemented; partial prediction completion requires preservation and adjudication, never restarting completed combinations in a new folder.

**Not executed:** reserved-archive fetching/opening, gap/holdout preparation, final holdout scoring, final prediction exports or test-metric rebuilding. The team must approve the exact configuration digest and execution revision with a named approver and UTC timestamp before those steps. The unapproved sign-off template is not authorization.


### November 29: authorized final evaluation completed

Training flights: **199,983**. Eligible test flights: **1,115,430**.

Test window: **[2025-11-02 00:00 UTC, 2026-01-02 00:00 UTC)**. Seed 42. Both checkpoints score identical eligible flights. Validation entries are mean ± population standard deviation across four folds and three seeds; test entries are the single frozen evaluation.

| Model | Checkpoint | Validation ROC-AUC | Validation AP | Test ROC-AUC | Test AP |
|---|---:|---:|---:|---:|---:|
| adaboost | 1h | 0.6838 ± 0.0128 | 0.3772 ± 0.0684 | 0.6940 | 0.4358 |
| adaboost | 6h | 0.6669 ± 0.0145 | 0.3390 ± 0.0670 | 0.6589 | 0.3842 |
| catboost | 1h | 0.6973 ± 0.0131 | 0.4008 ± 0.0699 | 0.7025 | 0.4522 |
| catboost | 6h | 0.6841 ± 0.0149 | 0.3668 ± 0.0702 | 0.6710 | 0.3997 |
| decision_tree | 1h | 0.6872 ± 0.0144 | 0.3876 ± 0.0738 | 0.6938 | 0.4394 |
| decision_tree | 6h | 0.6726 ± 0.0163 | 0.3480 ± 0.0708 | 0.6599 | 0.3834 |
| gradient_boosting | 1h | 0.6898 ± 0.0136 | 0.3919 ± 0.0711 | 0.6975 | 0.4470 |
| gradient_boosting | 6h | 0.6777 ± 0.0158 | 0.3540 ± 0.0697 | 0.6647 | 0.3891 |
| lightgbm | 1h | 0.7084 ± 0.0135 | 0.4158 ± 0.0735 | 0.7100 | 0.4611 |
| lightgbm | 6h | 0.6961 ± 0.0139 | 0.3785 ± 0.0745 | 0.6839 | 0.4114 |
| majority | 1h | 0.5000 ± 0.0000 | 0.2167 ± 0.0454 | 0.5000 | 0.2352 |
| majority | 6h | 0.5000 ± 0.0000 | 0.2167 ± 0.0454 | 0.5000 | 0.2352 |
| pca_rf | 1h | 0.7028 ± 0.0129 | 0.4071 ± 0.0758 | 0.7039 | 0.4513 |
| pca_rf | 6h | 0.6861 ± 0.0137 | 0.3644 ± 0.0750 | 0.6739 | 0.3907 |
| pca_rf_control | 1h | 0.7056 ± 0.0137 | 0.4125 ± 0.0748 | 0.7080 | 0.4566 |
| pca_rf_control | 6h | 0.6945 ± 0.0145 | 0.3773 ± 0.0728 | 0.6778 | 0.3945 |
| random_forest | 1h | 0.7056 ± 0.0137 | 0.4125 ± 0.0748 | 0.7080 | 0.4565 |
| random_forest | 6h | 0.6946 ± 0.0145 | 0.3773 ± 0.0728 | 0.6777 | 0.3943 |
| xgboost | 1h | 0.6998 ± 0.0143 | 0.4053 ± 0.0729 | 0.7057 | 0.4571 |
| xgboost | 6h | 0.6870 ± 0.0154 | 0.3693 ± 0.0731 | 0.6750 | 0.4045 |

All 20 test score pairs were independently rebuilt from saved predictions by the frozen audit tool, checking exact flight identities, labels and valid probabilities and agreeing with scorer metrics within 1e-12. Prediction paths and hashes are in prediction_inventory.json.

Preparation recovery: the first attempt failed TLS certificate verification; the second stopped on a truncated October ZIP before scoring. The truncated file and original receipt are preserved in the execution checkout. October was completed using HTTP range resume, all three archives passed CRC validation, and the empty failed preparation directory was removed. The third attempt performed the only test scoring run. No model settings changed and no completed predictions were rerun.

Execution checkout: `/Users/dayalgupta/Desktop/flight-final-200k-execution`. Frozen revision: `a165c27d043eb8c9690d0e53a500d00010756e0a`.

Approval was recorded from Dayal Gupta’s explicit instruction in this chat to complete the final evaluation. No other team-member signatures are asserted. The original preparation/readiness package is preserved as pre-test evidence; current completion is recorded in results/g1_200k/final_evaluation/completion.json.
