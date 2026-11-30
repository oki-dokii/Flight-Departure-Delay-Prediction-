# Final fixed-200k G1 evaluation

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
