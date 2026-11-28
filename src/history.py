"""Identity and provenance contracts for prediction-time operational history."""

import hashlib
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G1_HISTORY_COLUMNS = ["scheduled_departure_utc", "actual_departure_utc", "Origin", "LATE"]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def builder_identity():
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    return {"git_revision": revision, "source_sha256": {
        name: file_sha256(ROOT / name) for name in (
            "src/prepare.py", "src/splits.py", "src/history.py",
            "src/features.py", "src/build_phase_b_features.py",
        )}}


def flight_ids(frame, *, unique=True, strict=False):
    """Use flight_id, never a concatenation's incidental row numbers.

    Legacy in-memory feature callers may supply a stable unnamed index. Persisted
    preparation/build inputs must supply nonmissing, nonblank string flight IDs.
    """
    ids = pd.Index(frame["flight_id"] if "flight_id" in frame else frame.index)
    if ids.isna().any() or (unique and ids.has_duplicates):
        raise ValueError("Flight IDs must be nonmissing and unique")
    if strict or ids.name == "flight_id":
        if len(ids) and (pd.api.types.infer_dtype(ids) != "string"
                         or any(not value or value != value.strip() for value in ids)):
            raise ValueError("Flight IDs must be nonblank, unpadded strings")
    return ids


def combine_history(*frames, strict=True):
    """Coalesce identical flight copies; reject conflicts, preserving first order.

    Inputs must project the same history fields. Comparing every supplied field
    prevents an arbitrary copy from choosing the event time or delay label.
    """
    normalized = []
    columns = None
    for frame in frames:
        ids = flight_ids(frame, unique=False, strict=strict)
        values = frame.drop(columns="flight_id", errors="ignore").copy(deep=False)
        if columns is None:
            columns = set(values.columns)
        elif columns != set(values.columns):
            raise ValueError("History sources must have the same projected columns")
        values.index = ids.rename("flight_id")
        normalized.append(values)
    pool = pd.concat(normalized)
    repeated = pool.index.duplicated(keep=False)
    if repeated.any():
        copies = pool.loc[repeated].reset_index().drop_duplicates()
        if copies.flight_id.duplicated().any():
            raise ValueError("Conflicting copies of the same flight ID in history")
        pool = pool.loc[~pool.index.duplicated(keep="first")]
    return pool
