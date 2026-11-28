"""Synthetic closed-holdout regressions; no reserved records or scorer calls."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from src import build_phase_b_features as builder
from src.features import EXPERIMENTAL_TAIL_PREDICTORS, build_features
from src.history import builder_identity, combine_history, file_sha256, flight_ids, verify_holdout_history
from src.prepare import HISTORY_CONTEXT_NAME, HISTORY_POLICY, prepare
from src.splits import DEVELOPMENT_END, OBSERVED, TEST_START, TIME, get_test_split


def flights(ids, scheduled, actual, late, origin="JFK"):
    return pd.DataFrame({
        TIME: pd.to_datetime(scheduled, utc=True),
        OBSERVED: pd.to_datetime(actual, utc=True), "LATE": late,
        "Origin": origin, "Dest": "BOS", "Reporting_Airline": "AA",
        "CRSElapsedTime": 60, "Distance": 200,
    }, index=pd.Index(ids, name="flight_id"))


class GapHistoryTests(unittest.TestCase):
    def setUp(self):
        self.dev = flights(["dev"], ["2025-10-30 23:30"], ["2025-10-30 23:45"], [1])
        self.target = flights(["target"], ["2025-11-02 00:00"], ["2025-11-02 00:20"], [1])
        actual = ["15:00:00", "16:00:00", "18:00:00", "14:59:59", "18:00:01",
                  "20:00:00", "21:30:00", "23:00:00", "19:59:59", "23:00:01"]
        actual = pd.to_datetime([f"2025-11-01 {t}" for t in actual], utc=True)
        late = [1, 0, 1, 0, 1, 0, 1, 0, 1, 1]
        scheduled = actual - pd.to_timedelta([20 * value for value in late], unit="min")
        self.context = flights([f"gap-{i}" for i in range(10)], scheduled, actual, late)

    def features(self, minutes, context=None, target=None):
        return build_features(
            self.target if target is None else target, pd.Timedelta(minutes=minutes),
            history_df=combine_history(self.dev, self.target,
                                       self.context if context is None else context),
            feature_group="G1")

    def test_original_defect_and_both_checkpoints_with_exact_boundaries(self):
        old_pool = pd.concat([self.dev, self.target])
        for minutes, fraction in [(360, 2 / 3), (60, 1 / 3)]:
            with self.subTest(minutes=minutes):
                old = build_features(self.target, pd.Timedelta(minutes=minutes), history_df=old_pool)
                self.assertEqual(old.loc["target", "origin_departures_3h"], 0)
                self.assertTrue(pd.isna(old.loc["target", "origin_late_rate_3h"]))
                fixed = self.features(minutes)
                # 6h: [15:00,18:00] = late, on-time, late => 3 and 2/3.
                # 1h: [20:00,23:00] = on-time, late, on-time => 3 and 1/3.
                # Events one second outside either end are excluded.
                self.assertEqual(fixed.loc["target", "origin_departures_3h"], 3)
                self.assertAlmostEqual(fixed.loc["target", "origin_late_rate_3h"], fraction, places=6)

    def test_post_checkpoint_events_and_target_outcomes_do_not_affect_features(self):
        for minutes, after in [(360, [4, 5, 6, 7, 8, 9]), (60, [9])]:
            context = self.context.copy()
            context.loc[context.index[after], OBSERVED] = pd.Timestamp("2025-11-03", tz="UTC")
            context.loc[context.index[after], "LATE"] = 0
            target = self.target.copy()
            # Even an implausibly early target event is excluded by identity.
            target.loc["target", OBSERVED] = target.loc["target", TIME] - pd.Timedelta(minutes=minutes)
            target.loc["target", "LATE"] = 0
            pd.testing.assert_frame_equal(self.features(minutes), self.features(minutes, context, target))
            own_in_history = build_features(
                target, pd.Timedelta(minutes=minutes),
                history_df=combine_history(self.dev, context, target), feature_group="G1")
            pd.testing.assert_frame_equal(self.features(minutes), own_in_history)

    def test_scheduled_gap_flight_label_unavailable_until_actual_departure(self):
        future = flights(["delayed-gap"], ["2025-10-31 23:00"], ["2025-11-02 01:00"], [1])
        for minutes in (360, 60):
            pd.testing.assert_frame_equal(self.features(minutes), self.features(
                minutes, pd.concat([self.context, future])))

    def test_duplicates_coalesce_and_conflicts_fail(self):
        for minutes in (360, 60):
            repeated = pd.concat([self.context, self.context, self.dev, self.target])
            pd.testing.assert_frame_equal(self.features(minutes), self.features(minutes, repeated))
            # Direct feature callers are protected as well as the assembly path.
            direct = build_features(self.target, pd.Timedelta(minutes=minutes), history_df=repeated)
            pd.testing.assert_frame_equal(self.features(minutes), direct)
        for column, value in [("LATE", 0), ("Origin", "BOS"),
                              (OBSERVED, pd.Timestamp("2025-11-01 15:01Z")),
                              (TIME, pd.Timestamp("2025-11-01 14:41Z"))]:
            conflict = self.context.iloc[[0]].copy()
            conflict[column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "Conflicting"):
                combine_history(self.context, conflict)

    def test_identity_validation(self):
        for bad in [None, "", " bad", 123]:
            frame = self.context.iloc[[0]].copy()
            frame.index = pd.Index([bad], name="flight_id")
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                combine_history(frame)
        with self.assertRaisesRegex(ValueError, "unique"):
            flight_ids(pd.concat([self.target, self.target]), strict=True)

    def test_empty_and_irrelevant_context_preserve_valid_behavior(self):
        # Use the gap events as ordinary history to make baseline nonempty.
        baseline = pd.concat([self.dev, self.context, self.target])
        other_airport = self.context.copy()
        other_airport.index = "other-" + other_airport.index
        other_airport["Origin"] = "LAX"
        too_old = self.dev.copy()
        too_old.index = pd.Index(["old"], name="flight_id")
        for minutes in (360, 60):
            expected = build_features(self.target, pd.Timedelta(minutes=minutes), history_df=baseline)
            for context in [self.context.iloc[:0], other_airport, too_old]:
                actual = build_features(self.target, pd.Timedelta(minutes=minutes),
                                        history_df=combine_history(baseline, context))
                pd.testing.assert_frame_equal(expected, actual)

    def test_membership_labels_and_nonmonotonic_target_order_are_preserved(self):
        second = self.target.copy()
        second.index = pd.Index(["a-target"], name="flight_id")
        second[TIME] += pd.Timedelta(minutes=30)
        second[OBSERVED] += pd.Timedelta(minutes=30)
        targets = pd.concat([self.target, second])  # Deliberately not ID sorted.
        history = combine_history(self.context, self.dev, targets)
        train, test = get_test_split(history)
        self.assertEqual(history.index[train].tolist(), ["dev"])
        self.assertEqual(history.index[test].tolist(), targets.index.tolist())
        pd.testing.assert_frame_equal(history.loc[targets.index], targets)
        for minutes in (360, 60):
            features = build_features(targets, pd.Timedelta(minutes=minutes), history_df=history)
            self.assertEqual(features.index.tolist(), targets.index.tolist())
            self.assertTrue(set(features.index).isdisjoint(self.context.index))

    def test_self_exclusion_uses_flight_id_column_not_incidental_indices(self):
        target = self.target.reset_index()
        target[OBSERVED] = pd.Timestamp("2025-11-01 18:00Z")
        target["LATE"] = 0
        pool = pd.concat([self.context.reset_index(), target], ignore_index=True)
        actual = build_features(target, pd.Timedelta(hours=6), history_df=pool)
        self.assertEqual(actual.loc[0, "origin_departures_3h"], 3)
        self.assertAlmostEqual(actual.loc[0, "origin_late_rate_3h"], 2 / 3, places=6)

    def test_gap_context_does_not_change_exploratory_aircraft_chain(self):
        def with_tail(frame):
            return frame.assign(Tail_Number="N1", tail_number_missing=False,
                                scheduled_arrival_utc=frame[TIME] + pd.Timedelta(hours=1),
                                actual_arrival_utc=frame[OBSERVED] + pd.Timedelta(hours=1))
        target, dev, context = map(with_tail, [self.target, self.dev, self.context])
        old_history = combine_history(dev, target)
        for minutes in (360, 60):
            old = build_features(target, pd.Timedelta(minutes=minutes),
                                 history_df=old_history, feature_group="G3")
            fixed = build_features(target, pd.Timedelta(minutes=minutes), history_df=old_history,
                                   congestion_history_df=combine_history(context, dev, target), feature_group="G3")
            columns = [p["name"] for p in EXPERIMENTAL_TAIL_PREDICTORS]
            pd.testing.assert_frame_equal(old[columns], fixed[columns])
            self.assertEqual(fixed.loc["target", "origin_departures_3h"], 3)

    def test_builder_accepts_explicit_empty_context_and_preserves_old_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dev_path, target_path, context_path = [root / f"{name}.parquet" for name in ("dev", "target", "context")]
            self.dev.reset_index().to_parquet(dev_path, index=False)
            self.target.reset_index().to_parquet(target_path, index=False)
            self.context.iloc[:0].reset_index().to_parquet(context_path, index=False)
            context_path.with_suffix(".json").write_text(json.dumps({
                "artifact_sha256": file_sha256(context_path), "rows": 0,
                "scheduled_start_inclusive": str(DEVELOPMENT_END),
                "scheduled_end_exclusive": str(TEST_START),
                "cleaning_policy": HISTORY_POLICY, "builder": builder_identity(),
            }))
            with patch.multiple(builder, ROOT=root, OUT_DIR=root / "features", MANIFEST_DIR=root / "manifests"):
                previous = Path.cwd()
                try:
                    os.chdir(root)
                    builder.build_phase_b_groups(["G1"], Path(dev_path.name), Path(target_path.name), Path(context_path.name))
                finally:
                    os.chdir(previous)
            for minutes in (360, 60):
                expected = build_features(self.target, pd.Timedelta(minutes=minutes),
                                          history_df=pd.concat([self.dev, self.target]))
                actual = pd.read_parquet(root / f"features/holdout/features_G1_{minutes}m.parquet").set_index("flight_id")
                pd.testing.assert_frame_equal(expected, actual, check_index_type=False)


def raw_row(date, origin, scheduled, actual=None, delay=0):
    return dict(FlightDate=date, Origin=origin, Dest="HNL", Tail_Number="N1",
                Cancelled=0, Diverted=0, CRSDepTime=scheduled,
                DepTime=scheduled if actual is None else actual, DepDelay=delay,
                CRSElapsedTime=60, ActualElapsedTime=60, CRSArrTime=1200, ArrTime=1200,
                Reporting_Airline="AA", Distance=200)


class FinalPreparationTests(unittest.TestCase):
    def test_frozen_preparation_and_builder_with_synthetic_archives_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, output = root / "raw", root / "processed"
            raw.mkdir()
            pd.DataFrame({"iata_code": ["HNL", "GUM"], "latitude_deg": [21, 13],
                          "longitude_deg": [-157, 144], "iso_country": ["US", "GU"]}).to_csv(
                              raw / "airports.csv", index=False)
            months = {
                10: [raw_row("2025-10-30", "HNL", 1359),  # 23:59 UTC: development.
                     raw_row("2025-10-30", "HNL", 1400),  # Exact gap lower bound.
                     raw_row("2025-10-31", "HNL", 2350)],  # November 1 UTC.
                11: [raw_row("2025-11-01", "GUM", 100),  # October 31 UTC from November archive.
                     raw_row("2025-11-01", "HNL", 1400),  # Exact test lower bound.
                     raw_row("2025-11-01", "HNL", 1359),
                     raw_row("2025-11-01", "HNL", 440, 500, 20),  # 15:00Z, late.
                     raw_row("2025-11-01", "HNL", 800),  # 18:00Z, on-time.
                     raw_row("2025-11-01", "HNL", 1000),  # 20:00Z, on-time.
                     raw_row("2025-11-01", "HNL", 1240, 1300, 20)],  # 23:00Z, late.
                12: [raw_row("2025-12-31", "HNL", 2350)],
            }
            for month, rows in months.items():
                path = raw / f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_{month}.zip"
                with ZipFile(path, "w") as archive:
                    archive.writestr("flights.csv", pd.DataFrame(rows).to_csv(index=False))
            with patch("src.prepare.TimezoneFinder") as finder:
                finder.return_value.timezone_at.side_effect = lambda lng, lat: (
                    "Pacific/Honolulu" if lng < 0 else "Pacific/Guam")
                prepare(raw, output, holdout=True)
            context_path = output / HISTORY_CONTEXT_NAME
            context = pd.read_parquet(context_path).set_index("flight_id")
            targets_path = output / "flights_holdout.parquet"
            targets = pd.read_parquet(targets_path).set_index("flight_id")
            self.assertEqual(context.index.tolist(), ["2025-10-1", "2025-10-2", "2025-11-0",
                                                     "2025-11-3", "2025-11-4", "2025-11-5",
                                                     "2025-11-6", "2025-11-2"])
            self.assertEqual(targets.index.tolist(), ["2025-11-1", "2025-12-0"])
            self.assertEqual(context.loc["2025-10-1", TIME], DEVELOPMENT_END)
            self.assertEqual(context.loc["2025-11-0", TIME], pd.Timestamp("2025-10-31 15:00Z"))
            self.assertEqual(targets.iloc[0][TIME], TEST_START)
            provenance = json.loads(context_path.with_suffix(".json").read_text())
            self.assertEqual(provenance["artifact_sha256"], file_sha256(context_path))
            self.assertEqual(provenance["builder"], builder_identity())
            self.assertEqual(len(provenance["source_sha256"]), 4)
            dev_path = output / "development.parquet"
            flights(["dev"], ["2025-10-30"], ["2025-10-30"], [0]).reset_index().to_parquet(dev_path, index=False)
            with patch.multiple(builder, ROOT=root, OUT_DIR=output / "features", MANIFEST_DIR=root / "manifests"):
                builder.build_phase_b_groups(["G1"], dev_path, targets_path, context_path)
            manifest_path = root / "manifests/holdout_manifest_G1.json"
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["development"]["path"], str(targets_path.relative_to(root)))
            self.assertEqual(manifest["history_provenance"]["history_context"]["rows"], 8)
            for checkpoint in manifest["checkpoints"]:
                features = pd.read_parquet(root / checkpoint["path"]).set_index("flight_id")
                self.assertEqual(features.index.tolist(), targets.index.tolist())
                self.assertEqual(features.loc["2025-11-1", "origin_departures_3h"], 2)
                self.assertEqual(features.loc["2025-11-1", "origin_late_rate_3h"], 0.5)
            verify_holdout_history(manifest_path, root=root)  # No scorer.
            changed = json.loads(manifest_path.read_text())
            changed["history_provenance"]["builder"]["git_revision"] = "stale"
            manifest_path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "differs from execution revision"):
                verify_holdout_history(manifest_path, root=root)
            manifest_path.write_text(json.dumps(manifest))
            feature_path = root / manifest["checkpoints"][0]["path"]
            saved = feature_path.read_bytes()
            feature_path.write_bytes(saved + b"changed")
            with self.assertRaisesRegex(ValueError, "feature hash mismatch"):
                verify_holdout_history(manifest_path, root=root)
            feature_path.write_bytes(saved)
            context_path.with_suffix(".json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_holdout_history(manifest_path, root=root)
            self.assertFalse((output / "final_once").exists())

    def test_missing_context_fails_before_any_flight_file_is_opened(self):
        with patch.object(builder.pq, "read_table", side_effect=AssertionError("opened records")):
            with self.assertRaisesRegex(ValueError, "explicit history context"):
                builder.build_phase_b_groups(["G1"], Path("unused"), Path("reserved"))

    def test_final_provenance_guard_rejects_legacy_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text("{}")
            with self.assertRaisesRegex(ValueError, "require frozen history context"):
                verify_holdout_history(manifest)


if __name__ == "__main__":
    unittest.main()
