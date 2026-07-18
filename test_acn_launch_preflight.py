import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.acn_launch_preflight import validate_packet


ROOT = Path(__file__).resolve().parent
PACKET = ROOT / "acn_launch_packet.json"


def _load_packet() -> dict:
    return json.loads(PACKET.read_text(encoding="utf-8"))


def _validate_modified(packet: dict) -> dict:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".json",
        delete=False,
    ) as handle:
        json.dump(packet, handle)
        path = Path(handle.name)
    try:
        return validate_packet(path, root=ROOT)
    finally:
        path.unlink()


class AcnLaunchPreflightTests(unittest.TestCase):
    def test_registered_packet_is_valid_but_never_launches(self):
        result = validate_packet(PACKET, root=ROOT)
        self.assertEqual(result["science_binding"], "valid")
        self.assertEqual(result["worst_case_cumulative_usd"], "165.00")
        self.assertEqual(result["authorization"], "pending")
        self.assertFalse(result["launch_permitted_by_preflight"])

    def test_retries_fail_closed(self):
        packet = _load_packet()
        packet["execution_contract"]["retries"] = 1
        with self.assertRaisesRegex(ValueError, "retries must equal 0"):
            _validate_modified(packet)

    def test_cost_total_is_recomputed(self):
        packet = _load_packet()
        packet["cost_contract"]["cumulative_cap_usd"] = "164.99"
        with self.assertRaisesRegex(ValueError, "cost cap mismatch"):
            _validate_modified(packet)

    def test_manifest_hash_fails_closed(self):
        packet = _load_packet()
        packet["science_binding"]["manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "manifest_sha256 mismatch"):
            _validate_modified(packet)

    def test_partial_authorization_fails_closed(self):
        packet = _load_packet()
        packet["one_shot_authorization"]["provider"] = "provider-name"
        with self.assertRaisesRegex(ValueError, "entirely null or entirely populated"):
            _validate_modified(packet)

    def test_exact_authorization_records_but_still_does_not_launch(self):
        packet = _load_packet()
        packet["one_shot_authorization"] = {
            "provider": "provider-name",
            "provider_offer_id": "offer-id",
            "maximum_cumulative_usd": "165.00",
        }
        result = _validate_modified(packet)
        self.assertEqual(result["authorization"], "recorded")
        self.assertFalse(result["launch_permitted_by_preflight"])

    def test_duplicate_packet_key_fails_closed(self):
        raw = PACKET.read_text(encoding="utf-8")
        duplicate = raw.replace(
            '  "schema_version": 1,',
            '  "schema_version": 1,\n  "schema_version": 1,',
            1,
        )
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".json",
            delete=False,
        ) as handle:
            handle.write(duplicate)
            path = Path(handle.name)
        try:
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                validate_packet(path, root=ROOT)
        finally:
            path.unlink()


if __name__ == "__main__":
    unittest.main()
