from __future__ import annotations

import json
import hashlib
import re
import tempfile
import unittest
from pathlib import Path

from scripts.parsimonia_checkpoint_preflight import (
    audit_local_readiness,
    validate_campaign,
)


ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / "parsimonia_checkpoint_campaign.json"
PROVENANCE = ROOT / "runpod/parsimonia-discovery-1337/repository-provenance.json"


def _load_campaign() -> dict:
    return json.loads(CAMPAIGN.read_text(encoding="utf-8"))


def _validate_modified(campaign: dict) -> dict:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".json",
        delete=False,
    ) as handle:
        json.dump(campaign, handle)
        path = Path(handle.name)
    try:
        return validate_campaign(
            path, root=ROOT, repository_provenance_path=None
        )
    finally:
        path.unlink()


class ParsimoniaCheckpointPreflightTests(unittest.TestCase):
    def test_remote_bootstrap_embedded_hashes_match_payload(self) -> None:
        run_sh = (
            ROOT / "runpod/parsimonia-discovery-1337/run.sh"
        ).read_text(encoding="utf-8")
        embedded = {
            variable: digest
            for digest, variable in re.findall(
                r"'([0-9a-f]{64})' \"\$(ENTRY|MANIFEST)\"", run_sh
            )
        }
        self.assertEqual(set(embedded), {"ENTRY", "MANIFEST"})
        paths = {
            "ENTRY": ROOT / "runpod/parsimonia-discovery-1337/remote_entrypoint.py",
            "MANIFEST": ROOT / "runpod/parsimonia-discovery-1337/remote-input-manifest.json",
        }
        for variable, path in paths.items():
            self.assertEqual(
                embedded[variable], hashlib.sha256(path.read_bytes()).hexdigest()
            )

    def test_registered_campaign_is_valid_and_never_launches(self) -> None:
        result = validate_campaign(
            CAMPAIGN, root=ROOT, repository_provenance_path=None
        )
        self.assertEqual(result["science_binding"], "valid")
        self.assertEqual(result["campaign_cap_usd"], "10.00")
        self.assertEqual(result["reserved_worst_case_usd"], "3.98")
        self.assertEqual(result["uncommitted_balance_usd"], "5.70")
        self.assertTrue(result["every_job_strictly_below_one_usd"])
        self.assertEqual(
            set(result["per_job_worst_case_usd"].values()),
            {"0.995"},
        )
        self.assertTrue(result["checkpoint_runner_ready"])
        self.assertTrue(result["immutable_image_ready"])
        self.assertFalse(result["provider_offer_ready"])
        self.assertFalse(result["launch_permitted_by_preflight"])

    def test_untouched_seed_is_locked_and_distinct(self) -> None:
        result = validate_campaign(
            CAMPAIGN, root=ROOT, repository_provenance_path=None
        )
        self.assertEqual(result["discovery_seed"], 1337)
        self.assertEqual(result["untouched_seeds"], [20260718, 20260719, 20260720])
        self.assertEqual(result["untouched_seed_status"], "confirmatory_registered_not_run")

    def test_job_at_or_above_one_dollar_fails_closed(self) -> None:
        campaign = _load_campaign()
        job = campaign["jobs"][0]
        job["maximum_billable_hours"] = "3.30"
        job["worst_case_charge_usd"] = "1.01"
        with self.assertRaisesRegex(ValueError, "strictly below"):
            _validate_modified(campaign)

    def test_central_ledger_counts_all_reservations(self) -> None:
        campaign = _load_campaign()
        campaign["cost_ledger"]["reserved_worst_case_usd"] = "0.92"
        with self.assertRaisesRegex(ValueError, "reserved_worst_case_usd mismatch"):
            _validate_modified(campaign)

    def test_retries_fail_closed(self) -> None:
        campaign = _load_campaign()
        campaign["execution_contract"]["retries"] = 1
        with self.assertRaisesRegex(ValueError, "execution_contract.retries"):
            _validate_modified(campaign)

    def test_validation_access_fails_closed(self) -> None:
        campaign = _load_campaign()
        campaign["science_registration"]["training_contract"]["validation_access_allowed"] = True
        with self.assertRaisesRegex(ValueError, "training-only protocol"):
            _validate_modified(campaign)

    def test_confirmatory_round_cannot_drift_from_frozen_registration(self) -> None:
        campaign = _load_campaign()
        untouched = campaign["science_registration"]["rounds"][1]
        untouched["discovery_result_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "frozen design registration"):
            _validate_modified(campaign)

    def test_provider_offer_binding_is_atomic(self) -> None:
        campaign = _load_campaign()
        campaign["provider_contract"]["offer_binding"]["provider_offer_id"] = "quote-only"
        with self.assertRaisesRegex(ValueError, "entirely null or entirely populated"):
            _validate_modified(campaign)

    def test_runner_hash_binding_fails_closed(self) -> None:
        campaign = _load_campaign()
        campaign["science_registration"]["checkpoint_runner"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
            _validate_modified(campaign)

    def test_partial_authorization_fails_closed(self) -> None:
        campaign = _load_campaign()
        campaign["authorization"]["authorized_by"] = None
        with self.assertRaisesRegex(ValueError, "entirely null or entirely populated"):
            _validate_modified(campaign)

    def test_registered_source_hash_is_checked(self) -> None:
        campaign = _load_campaign()
        campaign["science_registration"]["train_source_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "mismatch"):
            _validate_modified(campaign)

    def test_duplicate_json_key_fails_closed(self) -> None:
        raw = CAMPAIGN.read_text(encoding="utf-8")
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
                validate_campaign(
                    path, root=ROOT, repository_provenance_path=None
                )
        finally:
            path.unlink()

    def test_staged_repository_provenance_replaces_ambient_git_exactly(self) -> None:
        result = validate_campaign(
            CAMPAIGN, root=ROOT, repository_provenance_path=PROVENANCE
        )
        self.assertEqual(result["science_binding"], "valid")
        with tempfile.TemporaryDirectory() as temporary:
            tampered = json.loads(PROVENANCE.read_text(encoding="utf-8"))
            tampered["repository_ref"] = "0" * 40
            path = Path(temporary) / "provenance.json"
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                validate_campaign(
                    CAMPAIGN, root=ROOT, repository_provenance_path=path
                )

    def test_local_audit_is_read_only_and_cannot_launch(self) -> None:
        result = audit_local_readiness(CAMPAIGN, root=ROOT)
        self.assertFalse(result["network_contact_performed"])
        self.assertFalse(result["launch_ready"])
        self.assertTrue(result["blockers"])


if __name__ == "__main__":
    unittest.main()
