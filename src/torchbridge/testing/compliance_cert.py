# SPDX-License-Identifier: Apache-2.0
"""
Compliance Certificate

Validation certificate generated after a successful (or failed) cross-backend
comparison run. Provides a shareable JSON artifact that encodes:

  - Which model was validated and on which backends
  - The measured numerical divergence (max_diff, cosine_sim)
  - The tolerance threshold used
  - The pass/fail verdict
  - A fingerprint over every other field of the certificate

The fingerprint covers a canonical JSON serialisation of *every* field except
``fingerprint`` itself: sorted keys, no whitespace, and floats written with
``float.hex()`` so no precision is dropped. Changing, adding or removing any
field makes :func:`verify_certificate` return ``False``.

What the fingerprint proves depends on whether a key was used:

  - **Keyed** (``fingerprint_alg="hmac-sha256"``): set ``TORCHBRIDGE_CERT_KEY``
    (or pass ``key=``) and the fingerprint is an HMAC-SHA256. Nobody without
    the key can edit the certificate and produce a fingerprint that verifies,
    so this detects deliberate edits — but only for a verifier who holds the
    same secret. ``key_id`` records which key was used, not the key.
  - **Unkeyed** (``fingerprint_alg="sha256"``): a plain SHA-256 checksum. It
    detects accidental corruption only. Anyone who edits the certificate can
    recompute it, so it is not a signature and does not detect tampering.

Certificates written before the fingerprint covered every field have no
``fingerprint_version`` and a SHA-256 over six fields only (``model_id``,
``backend_a``, ``backend_b``, ``max_diff`` and ``tolerance_atol`` rounded to 12
decimal places, ``status``). :func:`verify_certificate` still checks them that
way when no key is given; ``timestamp``, ``cosine_sim`` and
``torchbridge_version`` of such a certificate are not checked at all.

This module does NOT submit certificates to an external service. It generates
a local JSON artifact. The "TorchBridge Verified" cloud attestation service
(v0.5.63+) will build on top of this format.

Usage::

    from torchbridge.testing.compliance_cert import (
        generate_certificate,
        verify_certificate,
    )

    cert = generate_certificate(
        model_id="Qwen/Qwen3-0.6B",
        backend_a="cuda",
        backend_b="rocm",
        max_diff=2.1e-6,
        cosine_sim=1.000000,
        tolerance_atol=1e-3,
        passed=True,
    )
    print(cert.to_json())
    # {"model_id": "Qwen/Qwen3-0.6B", ..., "status": "PASSED", "fingerprint": "a3f1..."}
    assert verify_certificate(cert)
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import importlib.metadata
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CERT_KEY_ENV = "TORCHBRIDGE_CERT_KEY"
"""Environment variable holding the HMAC key used to sign certificates."""

FINGERPRINT_VERSION = 2
"""Version of the fingerprint scheme: 2 covers every field (1 covered six)."""

_ALG_HMAC = "hmac-sha256"
_ALG_SHA256 = "sha256"


def _get_version() -> str:
    try:
        return importlib.metadata.version("torchbridge-ml")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


@dataclass
class ComplianceCertificate:
    """Compliance certificate for a TorchBridge validation run.

    Its ``fingerprint`` is an HMAC-SHA256 when generated with a key and a plain
    SHA-256 checksum otherwise; see the module docstring for what each proves.
    """

    model_id: str
    """Model path or HuggingFace model ID that was validated."""

    backend_a: str
    """Primary backend (e.g. ``"cuda"``)."""

    backend_b: str
    """Comparison backend (e.g. ``"rocm"``)."""

    timestamp: str
    """ISO 8601 UTC timestamp when the certificate was generated."""

    max_diff: float
    """Maximum absolute difference between backend outputs."""

    cosine_sim: float
    """Cosine similarity between backend outputs."""

    tolerance_atol: float
    """Absolute tolerance threshold used for pass/fail verdict."""

    status: str
    """``"PASSED"`` if max_diff <= tolerance_atol, otherwise ``"FAILED"``."""

    torchbridge_version: str
    """TorchBridge version that produced this certificate."""

    fingerprint: str
    """Hex digest over every other field. Changing any field invalidates it,
    but only an ``hmac-sha256`` fingerprint stops someone recomputing it."""

    fingerprint_alg: str = _ALG_SHA256
    """``"hmac-sha256"`` (keyed) or ``"sha256"`` (unkeyed checksum)."""

    key_id: str | None = None
    """Identifier of the HMAC key (not the key itself); ``None`` when unkeyed."""

    fingerprint_version: int = FINGERPRINT_VERSION
    """Fingerprint scheme version; see :data:`FINGERPRINT_VERSION`."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "backend_a": self.backend_a,
            "backend_b": self.backend_b,
            "timestamp": self.timestamp,
            "max_diff": self.max_diff,
            "cosine_sim": self.cosine_sim,
            "tolerance_atol": self.tolerance_atol,
            "status": self.status,
            "torchbridge_version": self.torchbridge_version,
            "fingerprint_version": self.fingerprint_version,
            "fingerprint_alg": self.fingerprint_alg,
            "key_id": self.key_id,
            "fingerprint": self.fingerprint,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def generate_certificate(
    model_id: str,
    backend_a: str,
    backend_b: str,
    max_diff: float,
    cosine_sim: float,
    tolerance_atol: float,
    passed: bool,
    key: str | bytes | None = None,
) -> ComplianceCertificate:
    """Generate a compliance certificate for a validation run.

    Args:
        model_id: Model path or HuggingFace model ID.
        backend_a: Primary backend name (e.g. ``"cuda"``).
        backend_b: Comparison backend name (e.g. ``"rocm"``).
        max_diff: Measured maximum absolute difference between outputs.
        cosine_sim: Measured cosine similarity between outputs.
        tolerance_atol: Absolute tolerance threshold that was applied.
        passed: ``True`` if the run passed (max_diff <= tolerance_atol).
        key: HMAC key. Defaults to ``$TORCHBRIDGE_CERT_KEY``; with neither,
            the fingerprint is an unkeyed SHA-256 checksum.

    Returns:
        :class:`ComplianceCertificate` whose fingerprint covers every field.
    """
    if not math.isfinite(max_diff):
        raise ValueError(f"max_diff must be a finite float, got {max_diff!r}")
    if not math.isfinite(cosine_sim):
        raise ValueError(f"cosine_sim must be a finite float, got {cosine_sim!r}")
    if not math.isfinite(tolerance_atol):
        raise ValueError(
            f"tolerance_atol must be a finite float, got {tolerance_atol!r}"
        )

    key_bytes = _resolve_key(key)
    cert = ComplianceCertificate(
        model_id=model_id,
        backend_a=backend_a.lower(),
        backend_b=backend_b.lower(),
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        # float() so a numpy/torch scalar is stored, hashed and serialised as
        # the same Python float a JSON reader gets back.
        max_diff=float(max_diff),
        cosine_sim=float(cosine_sim),
        tolerance_atol=float(tolerance_atol),
        status="PASSED" if passed else "FAILED",
        torchbridge_version=_get_version(),
        fingerprint="",
        fingerprint_alg=_ALG_HMAC if key_bytes is not None else _ALG_SHA256,
        key_id=_key_id(key_bytes) if key_bytes is not None else None,
    )
    cert.fingerprint = _compute_fingerprint(cert.to_dict(), key_bytes)
    return cert


def verify_certificate(
    cert: ComplianceCertificate | dict[str, Any] | str | os.PathLike[str],
    key: str | bytes | None = None,
) -> bool:
    """Check a certificate's fingerprint against its fields.

    Args:
        cert: A :class:`ComplianceCertificate`, its ``to_dict()`` form, or the
            path of a JSON file written by ``to_json()``.
        key: HMAC key. Defaults to ``$TORCHBRIDGE_CERT_KEY``.

    Returns:
        ``True`` only if the fingerprint matches. With a key, only an
        ``hmac-sha256`` certificate made with that key verifies: an unkeyed or
        pre-v2 certificate is rejected, since anyone could have recomputed it.
        Without a key, an unkeyed certificate verifies when its checksum
        matches — evidence against corruption, not against deliberate edits.

    Raises:
        ValueError: If the certificate is HMAC-signed and no key is available.
    """
    if isinstance(cert, ComplianceCertificate):
        data = cert.to_dict()
    elif isinstance(cert, dict):
        data = dict(cert)
    else:
        data = json.loads(Path(cert).read_text(encoding="utf-8"))

    fingerprint = data.get("fingerprint")
    if not isinstance(fingerprint, str):
        return False
    key_bytes = _resolve_key(key)

    if "fingerprint_version" not in data:
        # Pre-v2 certificate: six fields, unkeyed. Never acceptable when the
        # caller expects a signature.
        if key_bytes is not None:
            return False
        try:
            expected = _legacy_fingerprint_v1(
                model_id=data["model_id"],
                backend_a=data["backend_a"],
                backend_b=data["backend_b"],
                max_diff=float(data["max_diff"]),
                tolerance_atol=float(data["tolerance_atol"]),
                status=data["status"],
            )
        except (KeyError, TypeError, ValueError):
            return False
        return hmac.compare_digest(expected, fingerprint)

    if data["fingerprint_version"] != FINGERPRINT_VERSION:
        return False
    alg = data.get("fingerprint_alg")
    if alg == _ALG_HMAC:
        if key_bytes is None:
            raise ValueError(
                "certificate is signed with hmac-sha256; pass key= or set "
                f"{CERT_KEY_ENV} to verify it"
            )
        if data.get("key_id") != _key_id(key_bytes):
            return False
        expected = _compute_fingerprint(data, key_bytes)
    elif alg == _ALG_SHA256:
        if key_bytes is not None or data.get("key_id") is not None:
            return False
        expected = _compute_fingerprint(data, None)
    else:
        return False
    return hmac.compare_digest(expected, fingerprint)


def _resolve_key(key: str | bytes | None) -> bytes | None:
    """Return the HMAC key as bytes: *key* if given, else the env var, else None."""
    if key is None:
        env = os.environ.get(CERT_KEY_ENV)
        return env.encode("utf-8") if env else None
    key_bytes = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    if not key_bytes:
        raise ValueError("certificate key must not be empty")
    return key_bytes


def _key_id(key: bytes) -> str:
    """Short, non-secret identifier for *key*, so a verifier can tell which
    key a certificate needs without the certificate revealing it."""
    return hashlib.sha256(b"torchbridge-cert-key-id\x00" + key).hexdigest()[:16]


def _canonical_payload(data: dict[str, Any]) -> bytes:
    """Canonical bytes of every field except ``fingerprint``.

    Sorted keys, no whitespace, and every float written as ``float.hex()`` so
    two floats that differ in any bit produce different payloads.
    """
    payload = {
        k: v.hex() if isinstance(v, float) else v
        for k, v in data.items()
        if k != "fingerprint"
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _compute_fingerprint(data: dict[str, Any], key: bytes | None) -> str:
    """HMAC-SHA256 of the canonical payload with *key*, or SHA-256 without."""
    payload = _canonical_payload(data)
    if key is not None:
        return hmac.new(key, payload, hashlib.sha256).hexdigest()
    return hashlib.sha256(payload).hexdigest()


def _legacy_fingerprint_v1(
    model_id: str,
    backend_a: str,
    backend_b: str,
    max_diff: float,
    tolerance_atol: float,
    status: str,
) -> str:
    """Fingerprint of a pre-v2 certificate, kept only to verify old files.

    Covers six of the fields, with floats rounded to 12 decimal places.
    """
    payload = json.dumps(
        {
            "model_id": model_id,
            "backend_a": backend_a,
            "backend_b": backend_b,
            "max_diff": round(max_diff, 12),
            "tolerance_atol": round(tolerance_atol, 12),
            "status": status,
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
