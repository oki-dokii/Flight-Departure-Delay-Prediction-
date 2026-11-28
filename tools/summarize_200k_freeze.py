"""Publish development-only freeze evidence; never fabricate final test results."""
import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import pandas as pd

from src.history import file_sha256
from src.models_boosting import MODELS
from src.models_classical import phase_b_roster
from src.phase_b_classical import write_json

ROOT = Path(__file__).resolve().parents[1]
LABELS = dict(adaboost="AdaBoost", catboost="CatBoost", decision_tree="Decision Tree",
              gradient_boosting="Gradient Boosting", lightgbm="LightGBM", majority="Majority",
              pca_rf="PCA + Random Forest", pca_rf_control="Matched no-PCA forest",
              random_forest="Random Forest", xgboost="XGBoost")


def summarize(preparation, rehearsals, test_log):
    config = json.loads((preparation / "frozen_config.json").read_text())
    digest = file_sha256(preparation / "frozen_config.json")
    pairs = set(product((*phase_b_roster(config["classical_pair"]), *MODELS), (360, 60)))
    comparison = pd.read_csv(preparation / "october_comparison.csv")
    capacity = pd.read_csv(rehearsals / "capacity/capacity.csv")
    for frame in (comparison, capacity):
        if len(frame) != 20 or set(frame[["model", "checkpoint_minutes"]].itertuples(index=False, name=None)) != pairs:
            raise ValueError("Rehearsal evidence requires all 20 primary combinations")
    outcome_rows = []
    for phase, expected_train, mode in [("october", 179007, "fold_four_rehearsal"),
                                       ("capacity", config["final_training_rows"], "capacity_rehearsal")]:
        source = rehearsals / phase
        record = json.loads((source / "run.json").read_text())
        if (record["mode"] != mode or record["revision"] != config["frozen_revision"]
                or record["configuration_sha256"] != digest or record["training_rows"] != expected_train):
            raise ValueError("Rehearsal execution differs from the frozen configuration")
        if phase == "capacity" and record["training_ids_sha256"] != config["final_training_ids_sha256"]:
            raise ValueError("Capacity fitting membership differs from intended final refit")
        shutil.copyfile(source / "run.json", preparation / f"{phase}_run.json")
        receipts = []
        for name, minutes in sorted(pairs):
            receipt = json.loads((source / "fit_receipts" / f"{name}_{minutes}.json").read_text())
            if (receipt["configuration_sha256"] != digest or receipt["training_rows"] != expected_train
                    or receipt["revision"] != config["frozen_revision"]
                    or receipt["status"] != ("capacity_scored" if phase == "capacity" else "predictions_saved")):
                raise ValueError("Incomplete or mismatched per-fit rehearsal receipt")
            receipts.append(receipt)
            if name in MODELS:
                selection = receipt["boosting_selection"]
                outcome_rows.append(dict(phase=phase, model=name, checkpoint_minutes=minutes,
                    training_rows=expected_train, selected_rounds=selection["selected_rounds"],
                    boundary_utc=selection["boundary_utc"], inner_training_rows=selection["inner_training_rows"],
                    trailing_validation_rows=selection["trailing_validation_rows"]))
        write_json(preparation / f"{phase}_fit_receipts.json", receipts)
    capacity.to_csv(preparation / "capacity_summary.csv", index=False)
    pd.DataFrame(outcome_rows).to_csv(preparation / "boosting_rounds.csv", index=False)
    shutil.copyfile(test_log, preparation / "test_suite.log")
    log = test_log.read_text()
    if "\nOK\n" not in log or "FAILED" in log:
        raise ValueError("Regression suite has not passed")
    # Inventory filenames/receipts only, without opening operational holdout rows.
    inventory = []
    benchmark = Path(json.loads((preparation / "verification.json").read_text())["benchmark"])
    for checkout in (ROOT, benchmark.parents[2]):
        final = checkout / "data/processed/final_once"
        inventory.append(dict(checkout=str(checkout), final_once_exists=final.exists(),
                              final_files=sorted(p.name for p in final.iterdir()) if final.exists() else []))
        if final.exists():
            raise ValueError("Existing final directory requires recovery adjudication")
        for record_path in (checkout / "data/processed").rglob("run.json"):
            if json.loads(record_path.read_text()).get("mode") == "final":
                raise ValueError(f"Existing final receipt must be investigated: {record_path}")
    write_json(preparation / "final_output_inventory.json", dict(
        scanned_utc=datetime.now(timezone.utc).isoformat(), test_records_opened=False, checkouts=inventory))
    diff = subprocess.run(["git", "diff", "--unified=0", "c548988", config["frozen_revision"], "--", "src", "tests", "tools"],
                          cwd=ROOT, capture_output=True, text=True, check=True).stdout
    (preparation / "execution_source_review.diff").write_text(diff)
    summary = pd.read_csv(preparation / "validation/results_summary.csv")
    lines = [r"% Generated from verified validation/results_summary.csv; no test data.",
             r"\begin{center}\small", r"\begin{tabular}{lrrrr}\toprule",
             r" & \multicolumn{2}{c}{6 hours} & \multicolumn{2}{c}{1 hour} \\",
             r"Model & ROC-AUC & AP & ROC-AUC & AP \\\midrule"]
    for name in sorted(LABELS):
        cells = []
        for minutes in (360, 60):
            row = summary.loc[(summary.model == name) & (summary.checkpoint_minutes == minutes)].iloc[0]
            cells.extend(f"{row[m + '_mean']:.3f} $\\pm$ {row[m + '_std']:.3f}" for m in ("roc_auc", "pr_auc"))
        lines.append(LABELS[name] + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\bottomrule\end{tabular}\end{center}")
    (preparation / "validation_table.tex").write_text("\n".join(lines) + "\n")
    approval = dict(team_freeze_approved=False, authorize_holdout_access=False, approved_by="", approved_at_utc="",
                    experiment=config["experiment"], frozen_revision=config["frozen_revision"], configuration_sha256=digest)
    write_json(preparation / "signoff.template.json", approval)
    evidence = ["verification.json", "validation_prediction_index.csv", "october_comparison.csv", "capacity_summary.csv",
                "october_run.json", "capacity_run.json", "october_fit_receipts.json", "capacity_fit_receipts.json",
                "boosting_rounds.csv", "history_replay.json", "machine.json", "source_identity.json", "package_verification.log",
                "test_suite.log", "final_output_inventory.json", "execution_source_review.diff",
                "validation/master_results.csv", "validation/results_summary.csv"]
    readiness = dict(programmatic_checks_passed=False, development_checks_passed=True, report_checks_passed=False,
                     test_accessed=False, final_evaluation_executed=False,
                     configuration_sha256=digest, frozen_execution_revision=config["frozen_revision"],
                     cohort_rows=config["cohort_rows"], final_training_rows=config["final_training_rows"],
                     test_bounds_utc=config["test_bounds_utc"], eligible_test_count=None,
                     outstanding=["Report rebuild, numeric checks and visual inspection",
                                  "Recorded team final-model freeze approval and authorization to open the reserved holdout"],
                     evidence_sha256={name: file_sha256(preparation / name) for name in evidence})
    write_json(preparation / "freeze_readiness.json", readiness)
    print(json.dumps(readiness, indent=2), flush=True)


def finalize_report(preparation, report_check, pdf, visual_review):
    from pypdf import PdfReader

    check = json.loads(report_check.read_text())
    visual = json.loads(visual_review.read_text())
    digest = file_sha256(pdf)
    pages = len(PdfReader(pdf).pages)
    if (check.get("passed") is not True or check.get("pdf_sha256") != digest
            or check.get("fixed_200k_validation_csv_sha256") != file_sha256(preparation / "validation/results_summary.csv")
            or visual.get("layout_clear") is not True or visual.get("pdf_sha256") != digest
            or visual.get("reviewed_pages") != list(range(1, pages + 1))):
        raise ValueError("The final PDF must pass numeric checks and a complete recorded visual review")
    for source, name in ((report_check, "report_check.json"), (visual_review, "report_visual_review.json")):
        if source.resolve() != (preparation / name).resolve():
            shutil.copyfile(source, preparation / name)
    path = preparation / "freeze_readiness.json"
    readiness = json.loads(path.read_text())
    if readiness.get("development_checks_passed") is not True:
        raise ValueError("Development freeze checks are incomplete")
    readiness.update(programmatic_checks_passed=True, report_checks_passed=True, report_pdf_sha256=digest,
                     outstanding=["Recorded team final-model freeze approval and authorization to open the reserved holdout"])
    for name in ("report_check.json", "report_visual_review.json"):
        readiness["evidence_sha256"][name] = file_sha256(preparation / name)
    write_json(path, readiness)
    print("All programmatic and report checks passed; team final-freeze sign-off remains outstanding", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--rehearsals", type=Path)
    parser.add_argument("--test-log", type=Path)
    parser.add_argument("--finalize-report-checks", type=Path)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--visual-review", type=Path)
    args = parser.parse_args()
    if args.finalize_report_checks:
        if not args.pdf or not args.visual_review:
            parser.error("Report finalization requires --pdf and --visual-review")
        finalize_report(args.preparation, args.finalize_report_checks, args.pdf, args.visual_review)
    else:
        if not args.rehearsals or not args.test_log:
            parser.error("Development summary requires --rehearsals and --test-log")
        summarize(args.preparation, args.rehearsals, args.test_log)
