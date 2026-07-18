import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.acn_gate import config_sha256, evaluate, load_manifest


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "acn_no_cap_gate.json"


def _write_evidence(directory: Path, manifest: dict, *, candidate_delta: float) -> None:
    for seed in manifest["protocol"]["seeds"]:
        for arm in manifest["arms"]:
            name = arm["name"]
            log_path = directory / f"seed-{seed}-{name}.log"
            log_path.write_text(f"synthetic {seed} {name}\n", encoding="utf-8")
            baseline = 1.2 + (seed % 3) * 0.001
            val_bpb = baseline if name == "baseline" else baseline - candidate_delta
            record = {
                "schema_version": 1,
                "seed": seed,
                "arm": name,
                "iterations": 20000,
                "max_wallclock_seconds": 0,
                "completed_steps": 20000,
                "final_val_bpb": val_bpb,
                "average_step_ms": 10.0 if name == "baseline" else 10.2,
                "artifact_bytes": 15000000,
                "config_sha256": config_sha256(manifest, seed, arm),
                "source_log_path": log_path.name,
                "source_log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
            }
            (directory / f"seed-{seed}-{name}.json").write_text(
                json.dumps(record), encoding="utf-8"
            )


class AcnGateTests(unittest.TestCase):
    def test_manifest_is_strict_and_binds_train_script(self):
        manifest = load_manifest(MANIFEST, root=ROOT)
        broken = copy.deepcopy(manifest)
        broken["protocol"]["unregistered"] = 1
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "broken.json"
            path.write_text(json.dumps(broken), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown"):
                load_manifest(path, root=ROOT)

    def test_manifest_rejects_duplicate_json_keys(self):
        raw = MANIFEST.read_text(encoding="utf-8")
        duplicate = raw.replace(
            '  "schema_version": 1,',
            '  "schema_version": 1,\n  "schema_version": 1,',
            1,
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "duplicate.json"
            path.write_text(duplicate, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                load_manifest(path, root=ROOT)

    def test_gate_graduates_only_to_equal_clock(self):
        manifest = load_manifest(MANIFEST, root=ROOT)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            _write_evidence(directory, manifest, candidate_delta=0.003)
            result = evaluate(manifest, directory)
        self.assertEqual(result["verdict"], "graduate_to_equal_clock")
        self.assertIn("not_record_eligible", result["quality_flags"])

    def test_gate_rejects_missing_evidence(self):
        manifest = load_manifest(MANIFEST, root=ROOT)
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "missing"):
                evaluate(manifest, Path(temporary))

    def test_gate_rejects_duplicate_evidence_keys(self):
        manifest = load_manifest(MANIFEST, root=ROOT)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            _write_evidence(directory, manifest, candidate_delta=0.003)
            path = directory / "seed-1337-baseline.json"
            raw = path.read_text(encoding="utf-8")
            path.write_text(
                raw.replace(
                    '"schema_version": 1,',
                    '"schema_version": 1, "schema_version": 1,',
                    1,
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                evaluate(manifest, directory)


if __name__ == "__main__":
    unittest.main()
