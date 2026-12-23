# SPDX-License-Identifier: Apache-2.0
"""Tests for the matmul precision probe.

Reduced-precision formats are simulated on CPU by rounding the matmul inputs
before an fp32 matmul: fp16 / bf16 by a cast round trip, TF32 by rounding or
truncating the fp32 bit pattern to 10 mantissa bits.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest
import torch

from torchbridge.testing.precision_probe import (
    PROBE_VALUE,
    PrecisionProbeResult,
    classify_exact,
    classify_statistical,
    probe_matmul_precision,
)

# ---------------------------------------------------------------------------
# Input-rounding simulators
# ---------------------------------------------------------------------------


def _round_mantissa(t: torch.Tensor, bits: int, truncate: bool = False) -> torch.Tensor:
    """Round fp32 ``t`` to ``bits`` mantissa bits, keeping fp32's exponent range."""
    drop = 23 - bits
    raw = t.to(torch.float32).contiguous().view(torch.int32)
    if not truncate:  # round to nearest, ties to even
        raw = raw + ((raw >> drop) & 1) + ((1 << (drop - 1)) - 1)
    return (raw & ~((1 << drop) - 1)).view(torch.float32)


def _tf32_mm(truncate: bool = False):
    def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _round_mantissa(a, 10, truncate) @ _round_mantissa(b, 10, truncate)

    return mm


def _cast_mm(dtype: torch.dtype):
    def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a.to(dtype).to(torch.float32) @ b.to(dtype).to(torch.float32)

    return mm


def _bf16_trunc_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _round_mantissa(a, 7, True) @ _round_mantissa(b, 7, True)


# ---------------------------------------------------------------------------
# Numeric table from the issue, recomputed independently
# ---------------------------------------------------------------------------


class TestProbeConstants:
    def test_probe_value_exact_in_fp32_only(self):
        t = torch.tensor(PROBE_VALUE, dtype=torch.float64)
        assert t.float().double().item() == PROBE_VALUE == 1.0043954849243164
        assert t.half().double().item() == 1.0048828125
        assert t.bfloat16().double().item() == 1.0078125

    def test_simulated_tf32_rounding(self):
        t = torch.tensor([PROBE_VALUE], dtype=torch.float32)
        assert _round_mantissa(t, 10).item() == 1.0048828125
        assert _round_mantissa(t, 10, truncate=True).item() == 1.00390625

    def test_fp16_subnormal_loses_bits(self):
        scaled = torch.tensor(PROBE_VALUE * 2**-20, dtype=torch.float64)
        assert scaled.half().double().item() == 2**-20
        assert scaled.float().double().item() == pytest.approx(9.5787e-7, rel=1e-4)


# ---------------------------------------------------------------------------
# Pure classifiers
# ---------------------------------------------------------------------------


class TestClassifyExact:
    @pytest.mark.parametrize(
        "observed,scaled,expected",
        [
            (PROBE_VALUE, PROBE_VALUE * 2**-20, ("fp32", "exact")),
            (1.0048828125, 1.0048828125 * 2**-20, ("tf32", "nearest")),
            (1.00390625, 1.00390625 * 2**-20, ("tf32", "truncate")),
            (1.0048828125, 2**-20, ("fp16", "nearest")),
            (1.0048828125, 0.0, ("fp16", "nearest_ftz")),
            (1.0078125, 1.0078125 * 2**-20, ("bf16", "nearest")),
            (1.0, 2**-20, ("bf16", "truncate")),
        ],
    )
    def test_signatures(self, observed, scaled, expected):
        assert classify_exact(observed, scaled) == expected

    @pytest.mark.parametrize(
        "observed,scaled",
        [
            (1.5, 1.5 * 2**-20),  # no format
            (PROBE_VALUE, 2**-20),  # fp32 mantissa, fp16 range
            (1.0078125, 0.0),  # bf16 mantissa, flushed
        ],
    )
    def test_unknown(self, observed, scaled):
        assert classify_exact(observed, scaled) == ("unknown", "none")


class TestClassifyStatistical:
    @pytest.mark.parametrize(
        "err,group",
        [
            (3.5e-7, "fp32"),
            (2.8e-4, "10bit"),
            (4.4e-4, "10bit"),
            (2.4e-3, "bf16"),
            (3.3e-3, "bf16"),
            (0.5, "unknown"),
            (float("nan"), "unknown"),
            (float("inf"), "unknown"),
        ],
    )
    def test_bands(self, err, group):
        assert classify_statistical(err) == group


# ---------------------------------------------------------------------------
# End-to-end probe on CPU
# ---------------------------------------------------------------------------


class TestProbeCPU:
    def test_real_fp32_matmul_reports_fp32(self):
        prev = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            r = probe_matmul_precision("cpu")
        finally:
            torch.set_float32_matmul_precision(prev)
        assert r.effective == "fp32"
        assert r.matches_requested
        assert r.evidence["exact"]["observed"] == 1.0043954849243164
        assert r.evidence["statistical"]["class"] == "fp32"
        assert r.evidence["statistical"]["max_rel_error"] < 1e-5

    @pytest.mark.parametrize(
        "mm,fmt,rounding",
        [
            (_tf32_mm(), "tf32", "nearest"),
            (_tf32_mm(truncate=True), "tf32", "truncate"),
            (_cast_mm(torch.float16), "fp16", "nearest"),
            (_cast_mm(torch.bfloat16), "bf16", "nearest"),
            (_bf16_trunc_mm, "bf16", "truncate"),
        ],
    )
    def test_simulated_formats(self, mm, fmt, rounding, caplog):
        with caplog.at_level(logging.WARNING, "torchbridge.testing.precision_probe"):
            r = probe_matmul_precision("cpu", matmul_fn=mm)
        assert r.effective == fmt
        assert r.evidence["exact"]["rounding"] == rounding
        assert not r.matches_requested
        assert "requested float32" in caplog.text

    def test_simulated_tf32_observed_values(self):
        r = probe_matmul_precision("cpu", matmul_fn=_tf32_mm())
        assert r.evidence["exact"]["observed"] == 1.0048828125
        assert r.evidence["exponent"]["observed"] == 1.0048828125 * 2**-20
        assert r.evidence["statistical"]["class"] == "10bit"

    def test_unknown_when_no_signature_matches(self):
        r = probe_matmul_precision(
            "cpu", matmul_fn=lambda a, b: (a @ b) * 1.5, statistical=False
        )
        assert r.effective == "unknown"
        assert "statistical" not in r.evidence

    def test_unknown_when_entries_not_uniform(self):
        def mm(a, b):
            c = a @ b
            c[1, 1] = 0.0
            return c

        r = probe_matmul_precision("cpu", matmul_fn=mm, statistical=False)
        assert r.effective == "unknown"
        assert r.evidence["exact"]["uniform"] is False

    def test_inconsistent_when_dense_path_differs(self):
        # Sparse probe matrices hit an fp32 path; dense ones get bf16 inputs.
        def mm(a, b):
            if bool((a == 0).float().mean() > 0.5):
                return a @ b
            return _cast_mm(torch.bfloat16)(a, b)

        r = probe_matmul_precision("cpu", matmul_fn=mm)
        assert r.evidence["exact"]["match"] == "fp32"
        assert r.evidence["statistical"]["class"] == "bf16"
        assert r.effective == "inconsistent"

    @pytest.mark.parametrize(
        "dtype,fmt",
        [(torch.float16, "fp16"), (torch.bfloat16, "bf16")],
    )
    def test_requested_half_types(self, dtype, fmt):
        r = probe_matmul_precision("cpu", requested=dtype)
        assert r.requested == str(dtype).removeprefix("torch.")
        assert r.effective == fmt
        assert r.matches_requested

    def test_rejects_unsupported_dtype(self):
        with pytest.raises(ValueError, match="requested"):
            probe_matmul_precision("cpu", requested=torch.float64)

    def test_rejects_bad_size(self):
        with pytest.raises(ValueError, match="size"):
            probe_matmul_precision("cpu", size=0)


class TestResult:
    def test_frozen_and_serialisable(self):
        r = probe_matmul_precision("cpu", statistical=False)
        with pytest.raises(dataclasses.FrozenInstanceError):
            r.effective = "bf16"  # type: ignore[misc]
        d = r.to_dict()
        assert d["requested"] == "float32"
        assert d["effective_matmul_inputs"] == "fp32"
        assert d["evidence"]["exact"]["expected_fp32"] == PROBE_VALUE

    def test_exported_from_testing_package(self):
        import torchbridge.testing as tbt

        assert tbt.probe_matmul_precision is probe_matmul_precision
        assert tbt.PrecisionProbeResult is PrecisionProbeResult


# ---------------------------------------------------------------------------
# Real hardware
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestProbeCUDA:
    def test_tf32_toggle(self):
        if torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("TF32 needs compute capability >= 8")
        prev = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            off = probe_matmul_precision("cuda")
            torch.backends.cuda.matmul.allow_tf32 = True
            on = probe_matmul_precision("cuda")
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
        assert off.effective == "fp32", off.evidence
        assert on.effective == "tf32", on.evidence
