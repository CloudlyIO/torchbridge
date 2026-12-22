"""
Unit tests for torchbridge.testing.compliance_cert.

Covers:
  - ComplianceCertificate field presence
  - status "PASSED" / "FAILED" derivation
  - timestamp is ISO 8601
  - torchbridge_version is a non-empty string
  - Fingerprint is a 64-char hex string (SHA256)
  - Fingerprint is deterministic (same inputs → same fingerprint)
  - verify_certificate: editing any field fails, keyed (HMAC) and unkeyed
  - Keyed certificates cannot be forged without the key (issue #144)
  - Pre-v2 certificates still verify with the six-field scheme
  - JSON serialisation round-trips correctly
  - Edge cases: max_diff=0.0, very small floats, model_id with path separators
  - Package-level import from torchbridge.testing
"""

import json
import re

import pytest

from torchbridge.testing.compliance_cert import (
    CERT_KEY_ENV,
    FINGERPRINT_VERSION,
    _compute_fingerprint,
    _legacy_fingerprint_v1,
    generate_certificate,
    verify_certificate,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cert(**kwargs):
    defaults = {
        "model_id": "Qwen/Qwen3-0.6B",
        "backend_a": "cuda",
        "backend_b": "rocm",
        "max_diff": 2.1e-6,
        "cosine_sim": 1.0,
        "tolerance_atol": 1e-3,
        "passed": True,
    }
    defaults.update(kwargs)
    return generate_certificate(**defaults)


# ---------------------------------------------------------------------------
# Field presence
# ---------------------------------------------------------------------------


class TestCertificateFields:
    def test_cert_has_model_id(self):
        c = _cert()
        assert c.model_id == "Qwen/Qwen3-0.6B"

    def test_cert_has_backend_a_lowercase(self):
        c = _cert(backend_a="CUDA")
        assert c.backend_a == "cuda"

    def test_cert_has_backend_b_lowercase(self):
        c = _cert(backend_b="ROCm")
        assert c.backend_b == "rocm"

    def test_cert_has_timestamp(self):
        c = _cert()
        assert isinstance(c.timestamp, str)
        assert len(c.timestamp) > 0

    def test_cert_has_max_diff(self):
        c = _cert(max_diff=1.5e-5)
        assert c.max_diff == 1.5e-5

    def test_cert_has_cosine_sim(self):
        c = _cert(cosine_sim=0.999)
        assert c.cosine_sim == 0.999

    def test_cert_has_tolerance_atol(self):
        c = _cert(tolerance_atol=1e-4)
        assert c.tolerance_atol == 1e-4

    def test_cert_has_torchbridge_version(self):
        c = _cert()
        assert isinstance(c.torchbridge_version, str)
        assert len(c.torchbridge_version) > 0

    def test_cert_has_fingerprint(self):
        c = _cert()
        assert isinstance(c.fingerprint, str)
        assert len(c.fingerprint) > 0


# ---------------------------------------------------------------------------
# Status derivation
# ---------------------------------------------------------------------------


class TestStatusDerivation:
    def test_status_passed_for_true(self):
        c = _cert(passed=True)
        assert c.status == "PASSED"

    def test_status_failed_for_false(self):
        c = _cert(passed=False)
        assert c.status == "FAILED"


# ---------------------------------------------------------------------------
# Timestamp format
# ---------------------------------------------------------------------------


class TestTimestamp:
    def test_timestamp_is_iso8601(self):
        c = _cert()
        # ISO 8601 UTC includes 'T' separator and '+00:00' or 'Z'
        assert "T" in c.timestamp
        assert "+" in c.timestamp or c.timestamp.endswith("Z")

    def test_timestamp_is_string(self):
        c = _cert()
        assert isinstance(c.timestamp, str)


# ---------------------------------------------------------------------------
# Fingerprint correctness
# ---------------------------------------------------------------------------


class TestFingerprint:
    def test_fingerprint_is_64_char_hex(self):
        c = _cert()
        assert re.fullmatch(r"[0-9a-f]{64}", c.fingerprint)

    def test_same_fields_same_fingerprint(self):
        d = _cert().to_dict()
        assert _compute_fingerprint(d, None) == _compute_fingerprint(dict(d), None)

    def test_cert_fingerprint_matches_compute(self):
        c = _cert()
        assert c.fingerprint == _compute_fingerprint(c.to_dict(), None)

    def test_unkeyed_cert_records_sha256(self, monkeypatch):
        monkeypatch.delenv(CERT_KEY_ENV, raising=False)
        c = _cert()
        assert c.fingerprint_alg == "sha256"
        assert c.key_id is None
        assert c.fingerprint_version == FINGERPRINT_VERSION


# ---------------------------------------------------------------------------
# Verification (issue #144: every field covered, keyed signing)
# ---------------------------------------------------------------------------


# One replacement value per field. Each must differ from what _cert() produces.
_FIELD_EDITS = {
    "model_id": "other/model",
    "backend_a": "cpu",
    "backend_b": "cpu",
    "timestamp": "2030-01-01T00:00:00+00:00",
    "max_diff": 5e-5,
    "cosine_sim": 0.5,
    "tolerance_atol": 1.0,
    "status": "FAILED",
    "torchbridge_version": "9.9.9",
    "fingerprint_version": 3,
    "fingerprint_alg": "md5",
    "key_id": "0000000000000000",
}


@pytest.fixture
def no_env_key(monkeypatch):
    monkeypatch.delenv(CERT_KEY_ENV, raising=False)


@pytest.mark.usefixtures("no_env_key")
class TestVerifyCertificate:
    def test_field_edits_cover_every_field(self):
        """Guards the parametrised test below: a new field must be added there."""
        fields = set(_cert().to_dict()) - {"fingerprint"}
        assert fields == set(_FIELD_EDITS)

    def test_fresh_unkeyed_cert_verifies(self):
        assert verify_certificate(_cert())

    @pytest.mark.parametrize("field", sorted(_FIELD_EDITS))
    def test_editing_any_field_fails_unkeyed(self, field):
        d = json.loads(_cert().to_json())
        d[field] = _FIELD_EDITS[field]
        assert not verify_certificate(d)

    @pytest.mark.parametrize("field", sorted(_FIELD_EDITS))
    def test_editing_any_field_fails_keyed(self, field):
        d = json.loads(_cert(key="secret").to_json())
        d[field] = _FIELD_EDITS[field]
        assert not verify_certificate(d, key="secret")

    def test_adding_a_field_fails(self):
        d = _cert().to_dict()
        d["extra"] = "x"
        assert not verify_certificate(d)

    def test_issue_144_uncovered_fields_now_detected(self):
        d = json.loads(
            _cert(max_diff=5e-4, tolerance_atol=1e-4, passed=False).to_json()
        )
        d.update(
            cosine_sim=1.0,
            timestamp="2030-01-01T00:00:00+00:00",
            torchbridge_version="9.9.9",
        )
        assert not verify_certificate(d)

    def test_sub_rounding_max_diff_change_detected(self):
        """The old scheme rounded max_diff to 12 decimals before hashing."""
        d = json.loads(_cert(max_diff=5e-4).to_json())
        d["max_diff"] += 4e-13
        assert not verify_certificate(d)

    def test_json_file_roundtrip_verifies(self, tmp_path):
        path = tmp_path / "cert.json"
        path.write_text(_cert(max_diff=0.1 + 0.2).to_json())
        assert verify_certificate(path)
        assert verify_certificate(str(path))

    def test_numpy_like_scalar_inputs_roundtrip(self, tmp_path):
        """A float subclass (as numpy.float64 is) must hash as the JSON float."""

        class F(float):
            pass

        path = tmp_path / "cert.json"
        path.write_text(_cert(max_diff=F(2.5e-6), cosine_sim=F(0.99)).to_json())
        assert verify_certificate(path)

    def test_missing_fingerprint_fails(self):
        d = _cert().to_dict()
        del d["fingerprint"]
        assert not verify_certificate(d)


@pytest.mark.usefixtures("no_env_key")
class TestKeyedCertificate:
    def test_keyed_cert_records_alg_and_key_id(self):
        c = _cert(key="secret")
        assert c.fingerprint_alg == "hmac-sha256"
        assert re.fullmatch(r"[0-9a-f]{16}", c.key_id)
        assert "secret" not in c.to_json()

    def test_keyed_cert_verifies_with_same_key(self):
        assert verify_certificate(_cert(key="secret"), key="secret")
        assert verify_certificate(_cert(key=b"secret"), key="secret")

    def test_keyed_cert_fails_with_other_key(self):
        assert not verify_certificate(_cert(key="secret"), key="other")

    def test_keyed_cert_without_key_raises(self):
        with pytest.raises(ValueError, match=CERT_KEY_ENV):
            verify_certificate(_cert(key="secret"))

    def test_key_read_from_env(self, monkeypatch):
        monkeypatch.setenv(CERT_KEY_ENV, "secret")
        c = _cert()
        assert c.fingerprint_alg == "hmac-sha256"
        assert verify_certificate(c)
        assert verify_certificate(c, key="secret")
        monkeypatch.delenv(CERT_KEY_ENV)
        assert not verify_certificate(c, key="other")

    def test_forging_without_key_fails(self):
        """Issue #144: flip FAILED to PASSED and recompute — no longer verifies."""
        d = json.loads(
            _cert(
                max_diff=5e-4, tolerance_atol=1e-4, passed=False, key="secret"
            ).to_json()
        )
        d.update(status="PASSED", max_diff=5e-5)
        d["fingerprint"] = _compute_fingerprint(d, None)
        assert not verify_certificate(d, key="secret")
        d["fingerprint"] = _compute_fingerprint(d, b"guess")
        assert not verify_certificate(d, key="secret")

    def test_downgrade_to_unkeyed_rejected_when_key_given(self):
        d = json.loads(_cert(key="secret").to_json())
        d.update(fingerprint_alg="sha256", key_id=None, status="FAILED")
        d["fingerprint"] = _compute_fingerprint(d, None)
        assert not verify_certificate(d, key="secret")

    def test_empty_key_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            _cert(key="")


@pytest.mark.usefixtures("no_env_key")
class TestLegacyCertificate:
    """Certificates written before fingerprint_version 2 (six fields, unkeyed)."""

    def _legacy(self):
        d = {
            "model_id": "Qwen/Qwen3-0.6B",
            "backend_a": "cuda",
            "backend_b": "cpu",
            "timestamp": "2026-12-14T11:24:10.942009+00:00",
            "max_diff": 5e-4,
            "cosine_sim": 0.9921,
            "tolerance_atol": 1e-4,
            "status": "FAILED",
            "torchbridge_version": "0.5.100",
        }
        d["fingerprint"] = _legacy_fingerprint_v1(
            d["model_id"],
            d["backend_a"],
            d["backend_b"],
            d["max_diff"],
            d["tolerance_atol"],
            d["status"],
        )
        return d

    def test_legacy_digest_is_unchanged(self):
        """Digest the pre-v2 code produced for these fields, pinned so old
        certificates keep verifying."""
        assert self._legacy()["fingerprint"] == (
            "a6236588d82026b011ad08e74b7dbfdd0773190ef96638330365216bac12f63f"
        )

    def test_legacy_cert_verifies_without_key(self):
        assert verify_certificate(self._legacy())

    def test_legacy_covered_field_edit_fails(self):
        d = self._legacy()
        d["status"] = "PASSED"
        assert not verify_certificate(d)

    def test_legacy_cert_rejected_when_key_given(self):
        assert not verify_certificate(self._legacy(), key="secret")


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


class TestSerialisation:
    def test_to_dict_is_json_serialisable(self):
        c = _cert()
        serialised = json.dumps(c.to_dict())
        assert len(serialised) > 0

    def test_to_json_parses_correctly(self):
        c = _cert()
        parsed = json.loads(c.to_json())
        assert parsed["status"] == "PASSED"
        assert "fingerprint" in parsed

    def test_to_dict_has_all_required_fields(self):
        c = _cert()
        d = c.to_dict()
        for field in (
            "model_id",
            "backend_a",
            "backend_b",
            "timestamp",
            "max_diff",
            "cosine_sim",
            "tolerance_atol",
            "status",
            "torchbridge_version",
            "fingerprint_version",
            "fingerprint_alg",
            "key_id",
            "fingerprint",
        ):
            assert field in d, f"Missing field: {field}"

    def test_to_json_fingerprint_survives_roundtrip(self):
        c = _cert()
        parsed = json.loads(c.to_json())
        assert parsed["fingerprint"] == c.fingerprint


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_max_diff_zero_is_valid(self):
        c = _cert(max_diff=0.0, passed=True)
        assert c.max_diff == 0.0
        assert c.status == "PASSED"

    def test_very_small_max_diff_preserved(self):
        c = _cert(max_diff=1e-12)
        assert c.max_diff == 1e-12

    def test_model_id_with_path_separators(self):
        c = _cert(model_id="/path/to/my/model.pt")
        assert c.model_id == "/path/to/my/model.pt"

    def test_failed_cert_json_serialisable(self):
        c = _cert(max_diff=0.5, passed=False)
        serialised = json.dumps(c.to_dict())
        assert "FAILED" in serialised


# ---------------------------------------------------------------------------
# Input validation (non-finite floats)
# ---------------------------------------------------------------------------


class TestInputValidation:
    def test_inf_max_diff_raises(self):
        with pytest.raises(ValueError, match="max_diff"):
            _cert(max_diff=float("inf"))

    def test_nan_max_diff_raises(self):
        with pytest.raises(ValueError, match="max_diff"):
            _cert(max_diff=float("nan"))

    def test_inf_cosine_sim_raises(self):
        with pytest.raises(ValueError, match="cosine_sim"):
            _cert(cosine_sim=float("inf"))

    def test_nan_cosine_sim_raises(self):
        with pytest.raises(ValueError, match="cosine_sim"):
            _cert(cosine_sim=float("nan"))

    def test_inf_tolerance_atol_raises(self):
        with pytest.raises(ValueError, match="tolerance_atol"):
            _cert(tolerance_atol=float("inf"))

    def test_nan_tolerance_atol_raises(self):
        with pytest.raises(ValueError, match="tolerance_atol"):
            _cert(tolerance_atol=float("nan"))

    def test_negative_inf_max_diff_raises(self):
        with pytest.raises(ValueError, match="max_diff"):
            _cert(max_diff=float("-inf"))


# ---------------------------------------------------------------------------
# Package-level import
# ---------------------------------------------------------------------------


class TestPackageExports:
    def test_importable_from_torchbridge_testing(self):
        from torchbridge.testing import (
            ComplianceCertificate,
            generate_certificate,
            verify_certificate,
        )

        assert ComplianceCertificate is not None
        assert generate_certificate is not None
        assert verify_certificate is not None
