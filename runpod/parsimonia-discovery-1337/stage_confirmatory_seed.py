#!/usr/bin/env python3
"""Reseal the sealed RunPod payload chain for one frozen confirmatory seed.

Usage: python3 stage_confirmatory_seed.py <seed> <attempt_id>
Rebinds run-config -> remote manifest -> run.sh -> input manifest -> packet.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
ROOT = JOB_DIR.parents[1]
CONFIRMATORY_SEEDS = {20260718, 20260719, 20260720, 20260721, 20260722}
SCREEN_SEEDS = {20260723, 20260724, 20260725, 20260726}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    seed = int(sys.argv[1])
    attempt_id = sys.argv[2]
    if seed in CONFIRMATORY_SEEDS:
        job_id = f"parsimonia-untouched-pair-{seed}"
    elif seed in SCREEN_SEEDS:
        job_id = f"parsimonia-screen-quad-{seed}"
    else:
        raise SystemExit("seed is not a frozen confirmatory or screen seed")

    run_config_path = JOB_DIR / "run-config.json"
    run_config = json.loads(run_config_path.read_text())
    run_config["job_id"] = job_id
    run_config["campaign_sha256"] = sha(ROOT / "parsimonia_checkpoint_campaign.json")
    run_config["repository_provenance_sha256"] = sha(JOB_DIR / "repository-provenance.json")
    run_config_path.write_text(json.dumps(run_config, indent=2) + "\n")

    remote_manifest_path = JOB_DIR / "remote-input-manifest.json"
    remote_manifest = json.loads(remote_manifest_path.read_text())
    for item in remote_manifest["files"]:
        path = ROOT.joinpath(*item["path"].split("/"))
        item["sha256"] = sha(path)
        item["bytes"] = path.stat().st_size
    remote_manifest_path.write_text(json.dumps(remote_manifest, indent=2) + "\n")

    run_sh_path = JOB_DIR / "run.sh"
    content = run_sh_path.read_text()
    content = re.sub(
        r"'[0-9a-f]{64}'( \"\$ENTRY\")",
        f"'{sha(JOB_DIR / 'remote_entrypoint.py')}'\\1",
        content,
    )
    content = re.sub(
        r"'[0-9a-f]{64}'( \"\$MANIFEST\")",
        f"'{sha(remote_manifest_path)}'\\1",
        content,
    )
    run_sh_path.write_text(content)

    input_manifest_path = JOB_DIR / "input-manifest.json"
    manifest = json.loads(input_manifest_path.read_text())
    entries = []
    for item in manifest["files"]:
        path = ROOT.joinpath(*item["path"].split("/"))
        entries.append(
            '    {"path": "%s", "sha256": "%s", "bytes": %d}'
            % (item["path"], sha(path), path.stat().st_size)
        )
    input_manifest_path.write_text(
        '{\n  "schema_version": 1,\n  "files": [\n' + ",\n".join(entries) + "\n  ]\n}\n"
    )

    recovery_path = JOB_DIR / "artifact-recovery.json"
    recovery = json.loads(recovery_path.read_text())
    recovery["local_destination"] = f"parameter-golf/{attempt_id}"
    recovery_path.write_text(json.dumps(recovery, indent=2) + "\n")

    packet_path = JOB_DIR / "launch-packet.json"
    packet = json.loads(packet_path.read_text())
    packet["campaign_id"] = "runpod-confirmatory-2026-07-19"
    packet["attempt_id"] = attempt_id
    packet["science_job_id"] = job_id
    packet["command"]["sha256"] = sha(run_sh_path)
    packet["input_manifest"]["sha256"] = sha(input_manifest_path)
    packet["artifact_recovery"]["sha256"] = sha(recovery_path)
    packet["shutdown_verification"]["sha256"] = sha(JOB_DIR / "shutdown-verification.json")
    packet_path.write_text(json.dumps(packet, indent=2) + "\n")

    print(
        json.dumps(
            {
                "seed": seed,
                "attempt_id": attempt_id,
                "science_job_id": job_id,
                "command_sha256": packet["command"]["sha256"],
                "input_manifest_sha256": packet["input_manifest"]["sha256"],
                "artifact_recovery_sha256": packet["artifact_recovery"]["sha256"],
                "shutdown_sha256": packet["shutdown_verification"]["sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
