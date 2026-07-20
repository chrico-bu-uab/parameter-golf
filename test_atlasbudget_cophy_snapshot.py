import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from parsimonia.atlas import save_trace_archive
from parsimonia.cophy_bridge import load_cophy_snapshot_api
from scripts.analyze_atlas_snapshot import analyze_from_config


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CoPhySnapshotTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, str]:
        methods = root / "methods.py"
        methods.write_text(
            "import numpy as np\n\n"
            "def knn_dimension_mle(positions, k):\n    return 2.0, 0.0\n\n"
            "def null_summary(null_values, real_value):\n"
            "    return {'mean': float(np.mean(null_values)), 'real': float(real_value)}\n",
            encoding="utf-8",
        )
        ref = "d" * 40
        provenance = root / "cophy-provenance.json"
        provenance.write_text(json.dumps({
            "schema_version": 1,
            "repository": "CoPhy",
            "commit": ref,
            "files": {
                "methods.py": {"sha256": _sha(methods), "bytes": methods.stat().st_size}
            },
        }), encoding="utf-8")
        return methods, provenance, ref

    def test_hash_bound_snapshot_loads_exact_api(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            methods, provenance, ref = self._fixture(Path(directory))
            api = load_cophy_snapshot_api(
                methods, _sha(methods), provenance, _sha(provenance), ref
            )
            self.assertEqual(api["knn_dimension_mle"]([[0]], 1), (2.0, 0.0))

    def test_snapshot_analysis_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            methods, provenance, ref = self._fixture(root)
            rng = np.random.default_rng(5)
            trace = root / "trace.npz"
            save_trace_archive(
                trace,
                rng.normal(size=(3, 24, 4)),
                np.column_stack([np.arange(24), np.zeros(24, dtype=int)]),
                ["embedding", "block_00", "readout"],
                {"schema_version": 1, "split_role": "training_probe_only"},
            )
            config = {
                "schema_version": 1,
                "trace_path": str(trace),
                "trace_sha256": _sha(trace),
                "output_path": str(root / "analysis.json"),
                "cophy_methods_path": str(methods),
                "cophy_methods_sha256": _sha(methods),
                "cophy_provenance_path": str(provenance),
                "cophy_provenance_sha256": _sha(provenance),
                "cophy_git_ref": ref,
                "k": 3,
                "n_null": 4,
                "seed": 17,
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = analyze_from_config(config_path)
            self.assertEqual(result["cophy_methods_sha256"], _sha(methods))
            self.assertEqual(result["sample_key_count"], 24)

    def test_tampered_methods_or_provenance_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            methods, provenance, ref = self._fixture(Path(directory))
            with self.assertRaisesRegex(ValueError, "methods SHA-256 mismatch"):
                load_cophy_snapshot_api(
                    methods, "0" * 64, provenance, _sha(provenance), ref
                )
            value = json.loads(provenance.read_text(encoding="utf-8"))
            value["commit"] = "e" * 40
            provenance.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                load_cophy_snapshot_api(
                    methods, _sha(methods), provenance, _sha(provenance), ref
                )

    def test_duplicate_provenance_key_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            methods, provenance, ref = self._fixture(Path(directory))
            raw = provenance.read_text(encoding="utf-8").replace(
                '"schema_version": 1', '"schema_version": 1, "schema_version": 1'
            )
            provenance.write_text(raw, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                load_cophy_snapshot_api(
                    methods, _sha(methods), provenance, _sha(provenance), ref
                )


if __name__ == "__main__":
    unittest.main()
