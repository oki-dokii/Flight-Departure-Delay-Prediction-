"""Identity and provenance contracts for prediction-time operational history."""

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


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


def verify_holdout_history(manifest, *, root=ROOT):
    """Check final input provenance/hashes without parsing any flight records."""
    document = json.loads(manifest.read_text())
    provenance = document.get("history_provenance", {})
    context = provenance.get("history_context")
    if not context:
        raise ValueError("Final features require frozen history context provenance")
    identity = builder_identity()
    if provenance.get("builder") != identity or context.get("builder") != identity:
        raise ValueError("Final history preparation/builder differs from execution revision")
    for path, expected in provenance["source_sha256"].items():
        if file_sha256(root / path) != expected:
            raise ValueError("Final history source hash mismatch")
    context_path = root / context["path"]
    if (file_sha256(context_path) != context["artifact_sha256"]
            or file_sha256(context_path.with_suffix(".json")) != context["provenance_sha256"]):
        raise ValueError("Final history context hash mismatch")
    for checkpoint in document["checkpoints"]:
        if file_sha256(root / checkpoint["path"]) != checkpoint["sha256"]:
            raise ValueError("Final checkpoint feature hash mismatch")
    return provenance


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
    pool = normalized[0] if len(normalized) == 1 else pd.concat(normalized)
    repeated = pool.index.duplicated(keep=False)
    if repeated.any():
        copies = pool.loc[repeated].reset_index().drop_duplicates()
        if copies.flight_id.duplicated().any():
            raise ValueError("Conflicting copies of the same flight ID in history")
        pool = pool.loc[~pool.index.duplicated(keep="first")]
    return pool
