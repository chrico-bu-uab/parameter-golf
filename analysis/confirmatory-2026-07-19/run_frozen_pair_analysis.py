#!/usr/bin/env python3
"""Mechanically run the frozen per-pair pipeline on one verified confirmatory pair.

Encodes exactly the parameters frozen in PARSIMONIA_CONFIRMATORY_DESIGN.md;
adds no analytic freedom. Usage:

    run_frozen_pair_analysis.py <seed> <verified_results_dir> <python>

Writes capture/analyze/ablate/predict configs under analysis/confirmatory-2026-07-19/<seed>/
and executes the four frozen scripts for both arms.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = Path(__file__).resolve().parent
DISCOVERY_ANALYSIS = ROOT / "analysis/parsimonia-discovery-pair-1337-runpod-15"
PROBE_MANIFEST_SHA = "d94595735633318d8efbd2f8b05d1cd058499f3f3866e82d6372eb3c6d6e1566"
COPHY_REF = "df8a534752fe795d0b36b3ca81667750145480aa"
CONFIRMATORY_SEEDS = {20260718, 20260719, 20260720, 20260721, 20260722}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    seed = int(sys.argv[1])
    results = Path(sys.argv[2]).resolve()
    python = sys.argv[3]
    if seed not in CONFIRMATORY_SEEDS:
        raise SystemExit("seed is not frozen for confirmation")
    probe_manifest = DISCOVERY_ANALYSIS / "probe_manifest.json"
    if sha(probe_manifest) != PROBE_MANIFEST_SHA:
        raise SystemExit("frozen probe manifest hash mismatch")

    work = WORK_ROOT / str(seed)
    work.mkdir(parents=True, exist_ok=True)
    campaign = json.loads((ROOT / "parsimonia_checkpoint_campaign.json").read_text())
    model_base = dict(campaign["science_registration"]["training_contract"]["model"])
    train_sha = sha(ROOT / "train_gpt.py")

    for arm, acn in (("baseline", False), ("acn", True)):
        checkpoint = results / f"{arm}-final-step-000256.pt"
        capture = {
            "schema_version": 1,
            "arm": arm,
            "seed": seed,
            "training_step": 256,
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": sha(checkpoint),
            "probe_manifest_path": str(probe_manifest),
            "probe_manifest_sha256": PROBE_MANIFEST_SHA,
            "output_path": str(work / f"atlas-{arm}.npz"),
            "train_gpt_sha256": train_sha,
            "device": "cpu",
            "dtype": "float32",
            "capture_batch_size": 8,
            "compile_atlas": False,
            "model": {**model_base, "acn_output": acn},
        }
        (work / f"capture-{arm}.json").write_text(json.dumps(capture, indent=2, sort_keys=True) + "\n")
        subprocess.run(
            [python, str(ROOT / "scripts/capture_atlas.py"), "--config", str(work / f"capture-{arm}.json")],
            check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
            env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
        )

        analyze = {
            "schema_version": 1,
            "trace_path": str(work / f"atlas-{arm}.npz"),
            "trace_sha256": sha(work / f"atlas-{arm}.npz"),
            "output_path": str(work / f"atlas-analysis-{arm}.json"),
            "cophy_path": "/Users/temp/PycharmProjects/CoPhy",
            "cophy_git_ref": COPHY_REF,
            "require_cophy_clean": False,
            "k": 10,
            "n_null": 1000,
            "seed": 1337,
        }
        (work / f"analyze-{arm}.json").write_text(json.dumps(analyze, indent=2, sort_keys=True) + "\n")
        subprocess.run(
            [python, str(ROOT / "scripts/analyze_atlas.py"), "--config", str(work / f"analyze-{arm}.json")],
            check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
            env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
        )

        ablation = {
            "schema_name": "parsimonia.layer_ablation_config",
            "schema_version": 1,
            "arm": arm,
            "seed": seed,
            "training_step": 256,
            "checkpoint_path": capture["checkpoint_path"],
            "checkpoint_sha256": capture["checkpoint_sha256"],
            "probe_manifest_path": capture["probe_manifest_path"],
            "probe_manifest_sha256": capture["probe_manifest_sha256"],
            "output_path": str(work / f"ablation-{arm}.json"),
            "train_gpt_sha256": train_sha,
            "device": "cpu",
            "dtype": "float32",
            "measurement_batch_size": 8,
            "compile_ablation": False,
            "bootstrap_draws": 1000,
            "bootstrap_seed": 1337,
            "intervention": "block_identity_bypass_after_skip",
            "loss": "cross_entropy_nats",
            "model": capture["model"],
        }
        (work / f"ablate-{arm}.json").write_text(json.dumps(ablation, indent=2, sort_keys=True) + "\n")
        subprocess.run(
            [python, str(ROOT / "scripts/measure_layer_ablation.py"), "--config", str(work / f"ablate-{arm}.json")],
            check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
            env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
        )

        predict = {
            "schema_name": "parsimonia.geometry_prediction_config",
            "schema_version": 1,
            "atlas_result_path": str(work / f"atlas-analysis-{arm}.json"),
            "atlas_result_sha256": sha(work / f"atlas-analysis-{arm}.json"),
            "ablation_result_path": str(work / f"ablation-{arm}.json"),
            "ablation_result_sha256": sha(work / f"ablation-{arm}.json"),
            "output_path": str(work / f"prediction-{arm}.json"),
            "feature": "neighbor_rearrangement",
            "expected_direction": "positive",
            "permutations": 8,
            "seed": 1337,
        }
        (work / f"predict-{arm}.json").write_text(json.dumps(predict, indent=2, sort_keys=True) + "\n")
        subprocess.run(
            [python, str(ROOT / "scripts/predict_layer_value.py"), "--config", str(work / f"predict-{arm}.json")],
            check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
            env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
        )
        print(f"seed {seed} arm {arm}: frozen pipeline complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
