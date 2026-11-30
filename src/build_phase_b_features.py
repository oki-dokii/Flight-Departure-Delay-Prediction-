"""Build full-scale Phase B checkpoint feature matrices and manifests (G0-G3).

Produces paired 360-minute and 60-minute Parquet files containing all 5,749,041
development flight IDs from flights_development_phase_b.parquet, along with
group-specific manifests compatible with P4's read_manifest()/paired_metadata()
and P1's final_run.py.

Frozen --holdout-parquet builds require --history-context-parquet from final
preparation. History-only rows never become feature targets.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.features import GROUP_PREDICTORS, build_features
from src.history import builder_identity, combine_history, file_sha256, flight_ids
from src.prepare import HISTORY_POLICY
from src.splits import DEVELOPMENT_END, OBSERVED, START, TEST_END, TEST_START, TIME, utc_column
from src.weather import load_weather_context

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEV_PARQUET = ROOT / "data/processed/flights_development_phase_b.parquet"
OUT_DIR = ROOT / "data/processed/phase_b"
MANIFEST_DIR = ROOT / "data/manifests"
SHA_PATH = ROOT / "results/feature_SHA256SUMS"

FLIGHT_ID = "flight_id"
RELEASE = "phase-b-data-v1"
REVISION = "phase-b-v1"

BASE_COLUMNS = [
    FLIGHT_ID,
    TIME,
    OBSERVED,
    "LATE",
    "Origin",
    "Dest",
    "Reporting_Airline",
    "CRSElapsedTime",
    "Distance",
]
TAIL_COLUMNS = [
    "Tail_Number",
    "tail_number_missing",
    "scheduled_arrival_utc",
    "actual_arrival_utc",
]
CHECKPOINT_MINUTES = (360, 60)


def _write_checkpoint_parquet(
    X_out: pd.DataFrame,
    out_path: Path,
    minutes: int,
    release: str,
    revision: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrow_table = pa.Table.from_pandas(X_out, preserve_index=False)
    existing_meta = arrow_table.schema.metadata or {}
    custom_meta = {
        b"checkpoint_minutes": str(minutes).encode("utf-8"),
        b"source_release": release.encode("utf-8"),
        b"feature_spec_revision": revision.encode("utf-8"),
    }
    arrow_table = arrow_table.replace_schema_metadata({**existing_meta, **custom_meta})
    pq.write_table(arrow_table, out_path, compression="zstd")


def build_phase_b_groups(
    groups: List[str],
    dev_parquet: Path = DEFAULT_DEV_PARQUET,
    holdout_parquet: Optional[Path] = None,
    history_context_parquet: Optional[Path] = None,
) -> None:
    if holdout_parquet is not None and history_context_parquet is None:
        raise ValueError("Frozen holdout features require an explicit history context artifact")
    if history_context_parquet is not None and holdout_parquet is None:
        raise ValueError("History context is only supplied during frozen final preparation")
    dev_parquet = dev_parquet.resolve()
    holdout_parquet = holdout_parquet.resolve() if holdout_parquet is not None else None
    history_context_parquet = history_context_parquet.resolve() if history_context_parquet is not None else None
    root = ROOT.resolve()
    t0 = time.time()
    identity = builder_identity()
    need_tail = "G3" in groups
    need_weather = any(g in ("G2", "G3") for g in groups)

    cols = list(BASE_COLUMNS) + (TAIL_COLUMNS if need_tail else [])
    print(f"Loading development dataset from {dev_parquet} ({len(cols)} columns)...")
    dev_df = pq.read_table(dev_parquet, columns=cols).to_pandas(ignore_metadata=True)
    flight_ids(dev_df, strict=True)
    dev_df = dev_df.set_index(FLIGHT_ID, verify_integrity=True)
    if not utc_column(dev_df, TIME).between(START, DEVELOPMENT_END, inclusive="left").all():
        raise ValueError("Development targets outside frozen window")
    print(f"Loaded {len(dev_df):,} development rows in {time.time() - t0:.2f}s.")

    if holdout_parquet is not None:
        print(f"Loading holdout dataset from {holdout_parquet}...")
        target_df = pq.read_table(holdout_parquet, columns=cols).to_pandas(ignore_metadata=True)
        flight_ids(target_df, strict=True)
        target_df = target_df.set_index(FLIGHT_ID, verify_integrity=True)
        if not utc_column(target_df, TIME).between(TEST_START, TEST_END, inclusive="left").all():
            raise ValueError("Holdout targets outside frozen window")
        # Keep the exploratory G3 chain unchanged; gap context feeds G1 only.
        history_df = combine_history(dev_df, target_df) if need_tail else None
        context_provenance = json.loads(history_context_parquet.with_suffix(".json").read_text())
        if (context_provenance["artifact_sha256"] != file_sha256(history_context_parquet)
                or context_provenance["scheduled_start_inclusive"] != str(DEVELOPMENT_END)
                or context_provenance["scheduled_end_exclusive"] != str(TEST_START)
                or context_provenance["cleaning_policy"] != HISTORY_POLICY
                or context_provenance.get("builder") != identity):
            raise ValueError("History context provenance differs from frozen preparation contract")
        context_df = pq.read_table(history_context_parquet, columns=BASE_COLUMNS).to_pandas(ignore_metadata=True)
        flight_ids(context_df, strict=True)
        context_df = context_df.set_index(FLIGHT_ID, verify_integrity=True)
        if (len(context_df) != context_provenance["rows"]
                or not utc_column(context_df, TIME).between(
                    DEVELOPMENT_END, TEST_START, inclusive="left").all()):
            raise ValueError("History context rows outside declared UTC gap")
        g1_columns = [c for c in BASE_COLUMNS if c != FLIGHT_ID]
        congestion_history = combine_history(
            context_df, dev_df[g1_columns], target_df[g1_columns])
        if not need_tail:
            history_df = congestion_history
        out_base = OUT_DIR / "holdout"
        manifest_prefix = "holdout_manifest"
        source_meta_rel = str(holdout_parquet.relative_to(root))
        print(f"Holdout mode: {len(target_df):,} target rows, {len(congestion_history):,} G1 history rows.")
    else:
        target_df = dev_df
        history_df = dev_df
        congestion_history = dev_df
        out_base = OUT_DIR
        manifest_prefix = "manifest"
        source_meta_rel = str(dev_parquet.relative_to(root))

    provenance = {"builder": identity, "history_rows": len(congestion_history),
                  "source_sha256": {str(dev_parquet.relative_to(root)): file_sha256(dev_parquet)}}
    if holdout_parquet is not None:
        provenance["source_sha256"].update({
            str(holdout_parquet.relative_to(root)): file_sha256(holdout_parquet),
            str(history_context_parquet.relative_to(root)): file_sha256(history_context_parquet),
        })
        provenance["history_context"] = {
            "path": str(history_context_parquet.relative_to(root)),
            "provenance_sha256": file_sha256(history_context_parquet.with_suffix(".json")),
            **context_provenance,
        }

    weather_obs, station_map = (None, None)
    if need_weather:
        weather_obs, station_map = load_weather_context()
        print(f"Loaded {len(weather_obs):,} weather observations across {len(station_map)} origin mappings.")

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    sha_entries = []

    for group in groups:
        from src.inbound import REVISION as G3_REVISION
        group_revision = G3_REVISION if group == "G3" else REVISION
        group_out = out_base / G3_REVISION if group == "G3" else out_base
        group_manifests = MANIFEST_DIR / G3_REVISION if group == "G3" else MANIFEST_DIR
        if group == "G3" and group_out.exists():
            raise FileExistsError("Preserve existing chain-v2 matrices; choose a new output directory")
        group_manifests.mkdir(parents=True, exist_ok=True)
        group_checks = []
        predictors = GROUP_PREDICTORS[group]
        feature_cols = [p["name"] for p in predictors]
        checkpoints_manifest = []

        for minutes in CHECKPOINT_MINUTES:
            cp_start = time.time()
            delta = pd.Timedelta(minutes=minutes)
            print(f"\n[{group} @ {minutes}m] Building {len(feature_cols)} features for {len(target_df):,} rows...")

            X = build_features(
                target_df,
                checkpoint_delta=delta,
                history_df=history_df,
                weather_obs=weather_obs,
                station_map=station_map,
                feature_group=group,
                congestion_history_df=congestion_history,
            )
            X_out = X[feature_cols].copy()
            X_out.insert(0, FLIGHT_ID, target_df.index.astype("string").values)

            out_path = group_out / f"features_{group}_{minutes}m.parquet"
            _write_checkpoint_parquet(X_out, out_path, minutes, RELEASE, group_revision)
            digest = file_sha256(out_path)
            rel_out = str(out_path.relative_to(ROOT))
            group_checks.append(f"{digest}  {rel_out}")
            if group != "G3":
                sha_entries.append(f"{digest}  {rel_out}")
            print(f"  Saved {rel_out} ({len(X_out):,} rows, {X_out.shape[1]} cols) in {time.time() - cp_start:.2f}s.")

            checkpoints_manifest.append({
                "offset_minutes": minutes,
                "path": rel_out,
                "source_release": RELEASE,
                "sha256": digest,
            })

        manifest_doc = {
            "development": {
                "path": source_meta_rel,
                "release": RELEASE,
            },
            "feature_spec_revision": group_revision,
            "checkpoints": checkpoints_manifest,
            "predictors": predictors,
            "history_provenance": provenance,
        }
        if group == "G3":
            (group_out / "SHA256SUMS").write_text("\n".join(group_checks) + "\n")
        manifest_path = group_manifests / f"{manifest_prefix}_{group}.json"
        manifest_path.write_text(json.dumps(manifest_doc, indent=2) + "\n")
        print(f"Wrote manifest {manifest_path.relative_to(ROOT)}")

    if holdout_parquet is None and sha_entries:
        SHA_PATH.parent.mkdir(parents=True, exist_ok=True)
        SHA_PATH.write_text("\n".join(sha_entries) + "\n")
        print(f"\nWrote SHA-256 checksums to {SHA_PATH.relative_to(ROOT)}")

    print(f"\nDone in {time.time() - t0:.2f}s.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["G0", "G1", "G2", "G3"],
        choices=list(GROUP_PREDICTORS),
        help="Feature groups to build",
    )
    parser.add_argument("--dev-parquet", type=Path, default=DEFAULT_DEV_PARQUET)
    parser.add_argument("--holdout-parquet", type=Path, default=None)
    parser.add_argument("--history-context-parquet", type=Path, default=None,
                        help="Gap-only operational records from prepare --holdout")
    args = parser.parse_args()
    build_phase_b_groups(
        groups=args.groups,
        dev_parquet=args.dev_parquet,
        holdout_parquet=args.holdout_parquet,
        history_context_parquet=args.history_context_parquet,
    )


if __name__ == "__main__":
    main()
