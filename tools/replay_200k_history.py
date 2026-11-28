"""Recompute all fixed-cohort G1 values from hash-pinned development-only history."""
import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.build_phase_b_features import BASE_COLUMNS
from src.evaluate import revision
from src.features import build_features
from src.history import file_sha256
from src.phase_b_classical import write_json
from src.run_classical import checkpoint_features, paired_metadata, read_manifest
from src.splits import DEVELOPMENT_END, OBSERVED, START, TIME, utc_column

ROOT = Path(__file__).resolve().parents[1]


def replay(history, output):
    sampling = json.loads((ROOT / "data/backup_200k/sampling.json").read_text())
    digest = file_sha256(history)
    if digest != sampling["source_sha256"]["flights_development_phase_b.parquet"]:
        raise ValueError("Unexpected full development history release")
    inputs = read_manifest(ROOT / "data/backup_200k/manifest_G1.json")
    meta = paired_metadata(inputs)
    pool = pq.read_table(history, columns=["flight_id", TIME, OBSERVED, "Origin", "LATE"]).to_pandas(
        ignore_metadata=True).set_index("flight_id", verify_integrity=True)
    if not utc_column(pool, TIME).between(START, DEVELOPMENT_END, inclusive="left").all():
        raise ValueError("Replay accepts development schedules only")
    pd.testing.assert_frame_equal(pool.loc[meta.index, [TIME, OBSERVED, "LATE"]],
                                  meta[[TIME, OBSERVED, "LATE"]], check_dtype=False)
    ids = pa.array(meta.index)
    batches = []
    for batch in pq.ParquetFile(history).iter_batches(columns=BASE_COLUMNS):
        selected = batch.filter(pc.is_in(batch["flight_id"], value_set=ids))
        if len(selected):
            batches.append(selected)
    targets = pa.Table.from_batches(batches).to_pandas(ignore_metadata=True).set_index("flight_id", verify_integrity=True).loc[meta.index]
    records = []
    for checkpoint in inputs.checkpoints:
        actual = build_features(targets, pd.Timedelta(minutes=checkpoint.minutes), history_df=pool, feature_group="G1")
        expected = checkpoint_features(checkpoint, inputs.schema, meta.index)
        equal = (actual.eq(expected) | (actual.isna() & expected.isna())).fillna(False)
        mismatches = int((~equal.all(axis=1)).sum())
        if mismatches:
            raise ValueError(f"G1 development replay differs at {checkpoint.minutes}m: {mismatches} targets")
        records.append(dict(checkpoint_minutes=checkpoint.minutes, history_rows=len(pool), targets=len(actual),
                            predictors=actual.shape[1], mismatched_targets=mismatches))
    write_json(output, dict(revision=revision(), history_sha256=digest, test_accessed=False,
                           replay_source_sha256=file_sha256(Path(__file__)), checkpoints=records))
    print(json.dumps(records, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    replay(**vars(parser.parse_args()))
