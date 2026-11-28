"""Execute the fixed 200k final protocol only after recorded team freeze approval.

No reserved records are accessed until the signed configuration, development
rehearsals, environment, execution revision and full-history hash pass the gate.
"""
import argparse
import json
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

from src import download
from src.build_phase_b_features import build_phase_b_groups
from src.evaluate import revision
from src.final_run import run
from src.history import file_sha256
from src.prepare import HISTORY_CONTEXT_NAME, prepare
from tools.freeze_audit import rebuild

ROOT = Path(__file__).resolve().parents[1]


def verify_freeze(preparation, signoff):
    config_path = preparation / "frozen_config.json"
    config = json.loads(config_path.read_text())
    approval = json.loads(signoff.read_text())
    required = dict(team_freeze_approved=True, authorize_holdout_access=True,
                    experiment="fixed_200k_G1_full_holdout", frozen_revision=config["frozen_revision"],
                    configuration_sha256=file_sha256(config_path))
    if any(approval.get(k) != v for k, v in required.items()) or not all(
            isinstance(approval.get(k), str) and approval[k].strip() for k in ("approved_by", "approved_at_utc")):
        raise ValueError("Recorded team final-freeze approval for this exact configuration is required")
    if revision() != config["frozen_revision"]:
        raise ValueError("Use the reviewed clean detached execution revision")
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout
    if status:
        raise ValueError("Execution checkout has tracked changes")
    if any(version(name) != expected for name, expected in config["runtime_versions"].items()):
        raise ValueError("Execution environment differs from the frozen package versions")
    readiness = json.loads((preparation / "freeze_readiness.json").read_text())
    if (readiness.get("programmatic_checks_passed") is not True
            or readiness.get("configuration_sha256") != file_sha256(config_path)):
        raise ValueError("Development checks and rehearsals must pass before test access")
    for name, expected in readiness["evidence_sha256"].items():
        if file_sha256(preparation / name) != expected:
            raise ValueError(f"Freeze evidence hash mismatch: {name}")
    return config_path, config


def execute(preparation, signoff, history_development):
    config_path, config = verify_freeze(preparation.resolve(), signoff.resolve())
    # The original full-development release is used only as event history.
    sampling = json.loads((ROOT / "data/backup_200k/sampling.json").read_text())
    expected = sampling["source_sha256"]["flights_development_phase_b.parquet"]
    if file_sha256(history_development) != expected:
        raise ValueError("Full operational history differs from the sampled source release")
    final_inputs = ROOT / "data/processed/final_inputs_200k"
    holdout_manifest = ROOT / "data/manifests/holdout_manifest_G1.json"
    final = ROOT / "data/processed/final_once"
    if final_inputs.exists() or final.exists() or holdout_manifest.exists():
        raise FileExistsError("Preserve existing final preparation/predictions; inspect recovery before proceeding")
    history = ROOT / "data/processed/flights_development_phase_b.parquet"
    history.parent.mkdir(parents=True, exist_ok=True)
    if history.exists():
        if file_sha256(history) != expected:
            raise ValueError("Existing development history has a different digest")
    else:
        shutil.copyfile(history_development, history)
    download.RAW = ROOT / "data/raw"
    download.RAW.mkdir(parents=True, exist_ok=True)
    names = [f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_{m}.zip" for m in (10, 11, 12)]
    for name in ["airports.csv", *names]:
        download.fetch((name, download.DOWNLOADS[name]))
    prepare(download.RAW, final_inputs, holdout=True)
    build_phase_b_groups(["G1"], history, final_inputs / "flights_holdout.parquet",
                         final_inputs / HISTORY_CONTEXT_NAME)
    run(ROOT / "data/backup_200k/manifest_G1.json", config_path, holdout_manifest=holdout_manifest)
    rebuilt = ROOT / "results/g1_200k/final_scores_rebuilt.csv"
    rebuild(final, config_path, holdout_manifest, rebuilt)
    print(f"Completed one final execution; independent metrics: {rebuilt}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--signoff", type=Path, required=True)
    parser.add_argument("--history-development", type=Path, required=True)
    execute(**vars(parser.parse_args()))
