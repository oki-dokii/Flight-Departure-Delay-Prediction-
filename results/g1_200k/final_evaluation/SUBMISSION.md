# Verify the final submission

[Prediction evidence release](https://github.com/oki-dokii/Flight-Departure-Delay-Prediction-/releases/tag/final-evaluation-2026-11-30)

Download `flight-final-evidence.tar.gz` and the release `SHA256SUMS` into an empty directory, then:

```sh
shasum -a 256 -c SHA256SUMS
tar -xzf flight-final-evidence.tar.gz
cd flight-final-evidence
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_final_package.py .
```

Expected result: verified=true, 20 prediction files, 1,115,430 eligible test flights, 199,983 training flights, metrics agreeing within 1e-12. No model training or BTS archives are required. The package verifier is also tracked at `tools/verify_final_package.py`.

Archive SHA-256: `6ec5681a2c77466aca816d6654491c1a5b98b1f912b293b12b830773979ed5d1`.
Archive bytes: 214,052,774.

The original prediction inventory and receipts retain absolute historical paths as execution provenance. `prediction_inventory.portable.json` maps each unchanged file into `predictions/` relative to the archive root. The verifier needs no original machine paths.

Execution revision: `a165c27d043eb8c9690d0e53a500d00010756e0a`. Benchmark-training revision: `c54898849d3e5fc089be843a16095ba7c9f9b8e4`. Reporting and exploratory correction code use the submission commit identified by the release tag; they do not redefine the frozen execution.

The package proves internal prediction integrity, cohort/label agreement and reconstructed metrics against recorded evidence. Independently reproducing cleaning and checkpoint features requires the original data/feature releases and frozen source. See the repository README for those training inputs; they are unnecessary for checking these final numbers.

G3 chain-v2 is exploratory, with development support audits and tests only. The old G3 scores are labeled legacy; a corrected predictive ablation was not rerun. Do not rerun the completed final evaluation.
