"""Final cohort guards and durable training-only boosting selection evidence."""
import unittest
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.final_run import check_frozen_cohort
from src.phase_b_boosting import ROUND_SELECTION_POLICY, fit_with_stopping
from src.phase_b_classical import id_digest
from src.splits import OBSERVED, TIME
from tools.execute_200k_final import verify_freeze
from tools.summarize_200k_freeze import finalize_report
from src.history import file_sha256


class FinalFreezeTests(unittest.TestCase):
    def test_report_gate_requires_matching_passed_pdf_checks_and_visual_record(self):
        try:
            from pypdf import PdfWriter
        except ImportError:
            self.skipTest("Install requirements-report.txt for PDF gate checks")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "validation").mkdir()
            summary = root / "validation/results_summary.csv"
            summary.write_text("synthetic validation fixture\n")
            pdf = root / "report.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=200, height=200)
            with pdf.open("wb") as stream:
                writer.write(stream)
            check = root / "check.json"
            record = dict(passed=False, pdf_sha256=file_sha256(pdf),
                          fixed_200k_validation_csv_sha256=file_sha256(summary))
            check.write_text(json.dumps(record))
            visual = root / "visual.json"
            visual.write_text(json.dumps(dict(layout_clear=True, pdf_sha256=file_sha256(pdf), reviewed_pages=[1])))
            (root / "freeze_readiness.json").write_text(json.dumps(dict(
                development_checks_passed=True, programmatic_checks_passed=False, evidence_sha256={})))
            with self.assertRaisesRegex(ValueError, "PDF must pass"):
                finalize_report(root, check, pdf, visual)
            record["passed"] = True
            check.write_text(json.dumps(record))
            finalize_report(root, check, pdf, visual)
            ready = json.loads((root / "freeze_readiness.json").read_text())
            self.assertTrue(ready["programmatic_checks_passed"])
            self.assertIn("team", ready["outstanding"][0])

    def test_missing_team_freeze_cannot_authorize_test_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "frozen_config.json").write_text(json.dumps({"frozen_revision": "frozen"}))
            approval = root / "approval.json"
            approval.write_text(json.dumps({"team_freeze_approved": False}))
            with self.assertRaisesRegex(ValueError, "team final-freeze approval"):
                verify_freeze(root, approval)

    def test_frozen_cohort_guard_rejects_enlargement_and_changed_fit_membership(self):
        meta = pd.DataFrame(index=pd.Index(["a", "b", "c"], name="flight_id"))
        config = dict(cohort_rows=3, cohort_ids_sha256=id_digest(meta.index), final_training_rows=2,
                      final_training_ids_sha256=id_digest(meta.index[[0, 1]]))
        check_frozen_cohort(config, meta, np.array([0, 1]))
        with self.assertRaisesRegex(ValueError, "frozen cohort"):
            check_frozen_cohort(config, meta.reindex(["a", "b", "c", "extra"]))
        with self.assertRaisesRegex(ValueError, "fitting membership"):
            check_frozen_cohort(config, meta, np.array([0, 2]))

    def test_round_selection_receipt_records_only_training_events_and_all_trials(self):
        times = pd.date_range("2025-01-01", periods=120, tz="UTC")
        meta = pd.DataFrame({TIME: times, OBSERVED: times, "LATE": np.arange(120) % 2})
        meta.loc[25, OBSERVED] = times[103]  # Not observable before inner cutoff.
        fitted = []

        class Constant:
            def fit(self, frame, y):
                fitted.append(frame.index.to_numpy())
                return self

            def predict_proba(self, frame):
                return np.full((len(frame), 2), 0.5)

        _, rounds, receipt = fit_with_stopping(meta[[TIME]], meta, np.arange(105),
                                              lambda n: Constant(), return_selection=True)
        self.assertEqual(rounds, 10)
        self.assertEqual(receipt["policy"], ROUND_SELECTION_POLICY)
        self.assertEqual([r["rounds"] for r in receipt["trials"]], [10, 30])
        self.assertNotIn(25, fitted[0])
        self.assertEqual(receipt["inner_training_ids_sha256"], id_digest(meta.index[fitted[0]]))
        self.assertEqual(receipt["inner_training_rows"], len(fitted[0]))
        np.testing.assert_array_equal(fitted[-1], np.arange(105))
        self.assertLess(max(fitted[-1]), 105)


if __name__ == "__main__":
    unittest.main()
