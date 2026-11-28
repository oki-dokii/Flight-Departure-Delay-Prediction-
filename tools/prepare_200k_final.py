"""Verify the published fixed 200k G1 experiment, without accessing holdout data.

Preparation is deliberately separate from the full-development freeze gate.
Saved prediction exports are read-only; all derived evidence uses a new folder.
"""
import argparse
import json
import platform
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.aggregate_results import KEY, aggregate
from src.evaluate import SEEDS, revision
from src.history import file_sha256
from src.models_boosting import MODELS
from src.models_classical import classical_from_recipe, phase_b_roster
from src.phase_b_boosting import ROUND_SELECTION_POLICY, pipeline
from src.phase_b_classical import build_fits, id_digest, load_experiment, write_json
from src.splits import DEVELOPMENT_END, OBSERVED, TEST_END, TEST_START, TIME

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data/backup_200k"
PUBLISHED = ROOT / "results/g1_200k"


def verify_package():
    hashes = {}
    for line in (PUBLISHED / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        actual = file_sha256(PACKAGE / name)
        if actual != expected:
            raise ValueError(f"200k package checksum mismatch: {name}")
        hashes[name] = actual
    inputs, schema, meta = load_experiment(PACKAGE / "manifest_G1.json", "G1", True, None)
    sampling = json.loads((PACKAGE / "sampling.json").read_text())
    if (len(meta) != 200000 or not meta.index.is_unique or not
            (meta[OBSERVED] > meta[TIME] - pd.Timedelta(hours=1)).all()
            or meta[TIME].dt.month.value_counts().sort_index().tolist() != sampling["sampled_by_month"]):
        raise ValueError("200k cohort differs from the frozen sampling design")
    return inputs, schema, meta, hashes


def verify_exports(benchmark, output, inputs, schema, meta):
    classical, boosting = benchmark / "classical", benchmark / "boosting"
    recipes = json.loads((PUBLISHED / "selected_recipes.json").read_text())
    boosting_recipes = json.loads((PUBLISHED / "boosting_recipes.json").read_text())
    for folder, experiment, recipe in [
        (classical, "classical_experiment.json", "selected_recipes.json"),
        (boosting, "boosting_experiment.json", "boosting_recipes.json"),
    ]:
        if json.loads((folder / "experiment.json").read_text()) != json.loads((PUBLISHED / experiment).read_text()):
            raise ValueError(f"Saved {folder.name} identity differs from published experiment")
        if json.loads((folder / recipe).read_text()) != json.loads((PUBLISHED / recipe).read_text()):
            raise ValueError(f"Saved {folder.name} recipes differ from published recipes")
        identity = json.loads((folder / "experiment.json").read_text())
        expected = dict(feature_group="G1", fit_mode="full_fold", pilot=True,
                        manifest_sha256=inputs.fingerprint, development_sha256=file_sha256(inputs.development),
                        feature_sha256={str(cp.minutes): file_sha256(cp.path) for cp in inputs.checkpoints},
                        cohort_ids_sha256=id_digest(meta.index))
        if any(identity.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Saved {folder.name} inputs/cohort mismatch")
    if recipes["seed"] != 42 or recipes["rehearsal_fit_mode"] != "full_fold":
        raise ValueError("Unexpected seed or selected validation training mode")
    for minutes in ("360", "60"):
        selected = recipes["classical_recipes"][minutes]
        pair = dict(selected["pca_rf"])
        if pair.pop("variance") != 0.9 or pair != selected["pca_rf_control"]:
            raise ValueError("PCA and no-PCA controls are not matched")
        for spec in selected.values():
            classical_from_recipe(schema, 42, spec)
        for name, spec in boosting_recipes["models"][minutes].items():
            if spec["rounds"] != "training_selected":
                raise ValueError("Unexpected boosting round policy")
            pipeline(name, schema, 42, spec["parameters"], spec["native"], 10)

    aggregate(classical, boosting / "aggregator_inputs", "g1_backup_200k", output / "validation")
    master = pd.read_csv(output / "validation/master_results.csv").sort_values(KEY).reset_index(drop=True)
    published = pd.read_csv(PUBLISHED / "master_results.csv").sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(master, published, check_like=True, atol=1e-12, rtol=0)
    expected_keys = set(product((*phase_b_roster(recipes["classical_pair"]), *MODELS), (360, 60), range(1, 5), SEEDS))
    if len(master) != 240 or set(master[KEY].itertuples(index=False, name=None)) != expected_keys:
        raise ValueError("Primary validation must have exactly 240 model/checkpoint/fold/seed rows")
    fits = {(keys["fold"], keys["seed"]): (valid, keys)
            for _, valid, keys in build_fits(meta, ("full_fold",))["full_fold"]}
    records = []
    for row in master.itertuples():
        valid, fit = fits[row.fold, row.seed]
        for key in ("train_rows", "validation_rows", "train_ids_sha256", "validation_ids_sha256"):
            if getattr(row, key) != fit[key]:
                raise ValueError(f"Validation fit provenance mismatch: {row.model}/{key}")
        folder = boosting if row.model in MODELS else classical
        identity = json.loads((folder / "experiment.json").read_text())
        expected_recipe = (boosting_recipes["models"] if row.model in MODELS else recipes["classical_recipes"])[
            str(row.checkpoint_minutes)][row.model]
        if json.loads(row.parameters) != expected_recipe:
            raise ValueError("Published per-fit recipe differs from selected recipe")
        path = folder / "predictions" / str(row.checkpoint_minutes) / row.model / f"{row.fold}-{row.seed}.parquet"
        frame = pd.read_parquet(path).set_index("flight_id", verify_integrity=True)
        expected = meta.iloc[valid]
        if not frame.index.equals(expected.index):
            raise ValueError(f"Saved prediction IDs differ: {path}")
        np.testing.assert_array_equal(frame.LATE, expected.LATE)
        pd.testing.assert_series_equal(frame.day, expected[TIME].dt.floor("D"), check_names=False)
        for key, value in dict(model=row.model, checkpoint_minutes=row.checkpoint_minutes, fold=row.fold,
                               seed=row.seed, fit_mode="full_fold", feature_group="G1", run_id=identity["run_id"]).items():
            if not frame[key].eq(value).all():
                raise ValueError(f"Saved prediction identity mismatch: {key}")
        p = frame.probability.to_numpy()
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError("Invalid saved validation probabilities")
        np.testing.assert_allclose([average_precision_score(expected.LATE, p), roc_auc_score(expected.LATE, p)],
                                   [row.pr_auc, row.roc_auc], atol=1e-12, rtol=0)
        records.append(dict(model=row.model, checkpoint_minutes=row.checkpoint_minutes, fold=row.fold,
                            seed=row.seed, rows=len(frame), sha256=file_sha256(path), path=str(path),
                            validation_ids_sha256=fit["validation_ids_sha256"]))
    pd.DataFrame(records).to_csv(output / "validation_prediction_index.csv", index=False)
    return recipes, boosting_recipes


def prepare(benchmark, output):
    if output.exists():
        raise FileExistsError("Preserve existing preparation evidence; choose a new output folder")
    inputs, schema, meta, hashes = verify_package()
    output.mkdir(parents=True)
    recipes, boosting = verify_exports(benchmark, output, inputs, schema, meta)
    eligible = (meta[OBSERVED] < DEVELOPMENT_END) & (meta[OBSERVED] > meta[TIME] - pd.Timedelta(hours=1))
    config = {**recipes, "models": boosting["models"], "frozen_revision": revision(),
              "experiment": "fixed_200k_G1_full_holdout", "cohort_rows": len(meta),
              "cohort_ids_sha256": id_digest(meta.index), "final_training_rows": int(eligible.sum()),
              "final_training_ids_sha256": id_digest(meta.index[eligible]),
              "development_inputs": dict(manifest_sha256=inputs.fingerprint,
                  development_sha256=file_sha256(inputs.development),
                  feature_sha256={str(cp.minutes): file_sha256(cp.path) for cp in inputs.checkpoints}),
              "boosting_round_selection": ROUND_SELECTION_POLICY,
              "test_bounds_utc": [str(TEST_START), str(TEST_END)],
              "test_eligibility": "actual_departure_utc > scheduled_departure_utc - 1 hour",
              "classification_threshold": 0.5,
              "runtime_environment": dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1"),
              "runtime_versions": {name: version(name) for name in (
                  "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "xgboost", "lightgbm", "catboost", "tzdata")},
              "configuration_source_sha256": {name: file_sha256(PUBLISHED / name) for name in (
                  "classical_experiment.json", "boosting_experiment.json", "selected_recipes.json", "boosting_recipes.json")}}
    write_json(output / "frozen_config.json", config)
    receipt = dict(status="development_verified_awaiting_rehearsals_and_team_freeze", test_accessed=False,
                   cohort_rows=len(meta), training_rows=int(eligible.sum()), validation_rows=240,
                   prediction_files=240, package_sha256=hashes,
                   configuration_sha256=file_sha256(output / "frozen_config.json"),
                   revision=revision(), benchmark=str(benchmark.resolve()),
                   python=platform.python_version(), platform=platform.platform(),
                   versions={name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow",
                                                              "xgboost", "lightgbm", "catboost", "tzdata")})
    write_json(output / "verification.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


def compare(benchmark, rehearsal, output):
    """Compare all 20 October exports with the saved seed-42 selected fits."""
    records = []
    for path in sorted(rehearsal.glob("*.parquet")):
        name, minutes = path.stem.rsplit("_", 1)
        folder = benchmark / ("boosting" if name in MODELS else "classical")
        saved = pd.read_parquet(folder / "predictions" / minutes / name / "4-42.parquet").set_index("flight_id").sort_index()
        actual = pd.read_parquet(path).sort_index()
        if not actual.index.is_unique or not actual.index.equals(saved.index):
            raise ValueError("October rehearsal IDs differ from saved selected exports")
        np.testing.assert_array_equal(actual.LATE, saved.LATE)
        np.testing.assert_allclose(actual.probability, saved.probability, rtol=1e-8, atol=1e-10)
        max_error = float(np.max(np.abs(actual.probability - saved.probability)))
        metrics = {}
        for metric, compute in [("roc_auc", roc_auc_score), ("pr_auc", average_precision_score)]:
            a, b = compute(actual.LATE, actual.probability), compute(saved.LATE, saved.probability)
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
            metrics[metric] = a
        records.append(dict(model=name, checkpoint_minutes=int(minutes), rows=len(actual),
                            max_probability_absolute_error=max_error, **metrics))
    expected = set(product((*phase_b_roster("random_forest"), *MODELS), (360, 60)))
    if {(r["model"], r["checkpoint_minutes"]) for r in records} != expected or len(records) != 20:
        raise ValueError("October rehearsal requires all 20 primary combinations")
    pd.DataFrame(records).to_csv(output, index=False, mode="x")
    print(f"Verified all {len(records)} October prediction files against selected exports", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-rehearsal", type=Path)
    options = parser.parse_args()
    if options.compare_rehearsal:
        compare(options.benchmark, options.compare_rehearsal, options.output)
    else:
        prepare(options.benchmark, options.output)
