# Primary selected 200k validation calibration

This retrospective development-validation analysis was completed **after** the frozen final evaluation. It did not inform model selection, recipes, thresholds or the final experiment. No model, preprocessing stage or calibrator was fitted. No holdout predictions or reserved raw archives were read. G3 is outside this analysis. The published release assets and historical frozen evidence are unchanged; the repository PDF adds these results for review only.

## Inputs and verification

All **240 exact selected exports** were found and verified: ten configurations, checkpoints 360/60 minutes, four chronological folds, seeds 42/73/101. `tables/source_predictions.csv` records original paths and SHA-256 values, matched against the original fixed-200k validation index. The reader validates the package's nine hashes, exact 200k cohort, experiment identities, full-fold fitting membership, unique IDs, labels, scheduled UTC days and per-fit provenance. AP and ROC-AUC reproduce the published validation scores within absolute tolerance 1e-12. The legacy `pilot=true` flag denotes an explicit subset in these original experiment receipts; the exact 200k cohort and manifest hashes distinguish this from the separate 20k pilot. Other cohorts, default runs, G0 and holdout inputs are rejected.

The original exports remain under the saved `flight-backup-200k/data/processed/backup_200k_g1` checkout. `src.p4_handoff` and `src.p5_calibration_handoff` describe the earlier handoff conventions; the latter packages a different pilot and must not be substituted here. This reader reuses the existing prediction identity validator and calibration definitions, with strict primary-cohort coverage and checksum checks.

## Methods and outputs

- `tables/per_export.csv`: Brier loss, signed bias (mean prediction minus observed prevalence), ECE, training-prevalence reference Brier, Brier skill, support and prevalence for each export. The reference is estimated from that export's **actual full-fold training members**, not its validation labels. A sampled-fit source is rejected rather than treated as full-fold. The hard majority model predicts zero probability; it is not the prevalence reference. Zero reference loss yields undefined (`NaN`) skill and an explicit `reference_degenerate` flag.
- `tables/aggregate.csv`: unweighted means and **population** standard deviations across four folds and three seeds for each of 20 model/checkpoint combinations. Mean skill is the mean of per-export skills, not a ratio of aggregate losses. Fold×seed spread is descriptive, not a confidence interval. Repeated predictions of the same flights are not independent observations; some seeds give identical probabilities. No repeated predictions are silently pooled.
- `tables/reliability_bins.csv`: per-export probability quantiles (up to ten bins), collapsing tied quantile edges, never splitting identical probabilities, omitting empty bins. Each occupied bin includes count, actual probability min/max, mean prediction and observed late fraction. Whole scheduled-UTC-day bootstrap intervals use 200 replicates, fixed seed 20261130 and fixed bin membership. Unsupported bootstrap replicates are omitted and support counts recorded; if none support a bin its interval is undefined. These conditional 95% percentile intervals do not include model refitting uncertainty or all between-day dependence.
- `figures/lightgbm_reliability.png`: both checkpoints, seed 42, four separate fold curves and bin counts. This is neither seed averaging nor the frozen final model. `figures/all_models_360.png` and `all_models_60.png` cover all configurations; marker area encodes relative bin support. All seeds' bins are available in the CSV.
- `provenance.json`: exact source identities and prediction hashes, analysis code revision/source hashes, settings, dependency versions and generated output hashes. `report_checks/` and `visual_review.json` describe the updated repository PDF; older report QA receipts remain historical.

## Findings

LightGBM has the lowest mean Brier and ECE among the ten configurations at both horizons. At six hours its Brier/skill/ECE/bias are **0.1546 / 0.0863 / 0.0337 / +0.0168**; at one hour they are **0.1506 / 0.1107 / 0.0257 / +0.0119**. This is improved risk accuracy, not perfect calibration. At seed 42, July and October show mean underprediction while August and September show overprediction. One-hour bias ranges from −0.0134 (July) to +0.0391 (September); six-hour September bias is +0.0540. No causal explanation is inferred.

One-hour AdaBoost has mean Brier **0.1773**, negative reference skill **−0.0541**, ECE **0.1439** and positive bias **0.1405**. Useful ranking therefore does not guarantee reliable probability levels. The PCA forest overpredicts more on average than its matched no-PCA control. The hard majority model has Brier **0.2167**, bias **−0.2167** and negative reference skill. Results condition on the fixed cohort and saved fitted models; they do not measure sensitivity to a new cohort draw or justify changing the frozen final model.

## Reproduction (no fitting)

Use the project's Python 3.12 environment with the saved validation exports available. Choose a new output directory:

```sh
python -m src.primary_calibration \
  --benchmark /path/to/flight-backup-200k/data/processed/backup_200k_g1 \
  --output reports/new_primary_200k_calibration \
  --bootstrap 200 --bootstrap-seed 20261130
python -m unittest discover -s tests -v
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=output/pdf reports/report.tex
python -m src.report_artifact_check --output reports/primary_200k_calibration/report_checks
```

If exports are missing, the reader reports their exact paths and stops. It does not regenerate predictions. The existing general `src.calibration` runner fits models and is **not** the reproduction command for this analysis. The source analysis revision and hashes are in `provenance.json`; later report commits do not redefine the frozen benchmark or final execution.
