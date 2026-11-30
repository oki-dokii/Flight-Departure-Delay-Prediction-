# Verification actually executed

Implementation revision: `56381109dc656593c538afda28c8c021b24b7e03`.

- Full suite: **118 passing tests**, including 15 new hand-calculated weather contracts. `unittest.log` contains synthetic fixtures only; test names mentioning holdout refer to synthetic fixtures.
- All four latency variants and both checkpoints built successfully on synthetic files; original inputs remained hash-identical. No real corrected weather matrix was built.
- Static catalog/development-flight mapping audit: verified development-source SHA; 5,749,040 eligible flights; 5,724,666 candidate mappings. This is not weather coverage.
- PDF rebuilt with `latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=output/pdf reports/report.tex`; 24 pages rendered and visually inspected.
- Numeric check: `python -m src.report_artifact_check --manifest reports/weather_v2/report_claims.json --output reports/weather_v2/report_checks`; 98 registered values plus existing validation/final/calibration table checks passed. Only committed published summary tables were read, never prediction payloads.
- Protected paths unchanged from base f40a4f8; G0/G1/G3 registry rows identical; G0/G1 synthetic features bit-identical. See `preservation_check.json`.

No raw bounded development weather exists locally. Whole/per-variable missingness, weather coverage, age distributions, corrected normalization changes, paired AP/ROC-AUC and empirical latency sensitivity remain unmeasured. The feature-building command in README is prepared for future bounded raw input, not executed on actual observations. No primary fit, holdout-flight/prediction read, reserved weather read, final scoring or release modification occurred. Historical G2/G3 scores have not been replaced.
