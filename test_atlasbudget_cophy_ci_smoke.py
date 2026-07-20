import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "scripts/smoke_atlasbudget_cophy_snapshot.py"
SPEC = importlib.util.spec_from_file_location("atlasbudget_cophy_ci_smoke", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class AtlasBudgetCoPhyCISmokeTests(unittest.TestCase):
    def test_committed_dependency_bundle_is_hash_complete(self):
        bundle = ROOT / "runpod/atlasbudget-a1"
        rows = MODULE.validate_lock(
            bundle / "dependency-lock.json",
            bundle / "wheels",
        )
        self.assertEqual(len(rows), 10)
        self.assertEqual(
            {row["distribution"]: row["version"] for row in rows},
            MODULE.EXPECTED_PACKAGES,
        )

    def test_committed_cophy_snapshot_is_exact(self):
        bundle = ROOT / "runpod/atlasbudget-a1/cophy"
        self.assertEqual(
            MODULE.sha256_file(bundle / "methods.py"),
            MODULE.EXPECTED_METHODS_SHA256,
        )
        provenance = json.loads(
            (bundle / "snapshot-provenance.json").read_text(encoding="utf-8")
        )
        self.assertEqual(provenance["commit"], MODULE.EXPECTED_COPHY_REF)
        self.assertEqual(
            provenance["files"],
            {
                "methods.py": {
                    "bytes": (bundle / "methods.py").stat().st_size,
                    "sha256": MODULE.EXPECTED_METHODS_SHA256,
                }
            },
        )


if __name__ == "__main__":
    unittest.main()
