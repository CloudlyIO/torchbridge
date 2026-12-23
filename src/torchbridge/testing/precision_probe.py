# SPDX-License-Identifier: Apache-2.0
"""
Matmul precision probe.

Measures the input format a device actually uses for a matmul, instead of
trusting the precision flags. Flags say what was requested; on NVIDIA, TF32 is
controlled by several flags and an environment override, on TPU XLA's default
fp32 matmul precision is a reduced (bf16-input) pass, and on CPU oneDNN may use
bf16 for fp32 matmul under ``float32_matmul_precision("medium")``. The probe
runs a few matmuls whose answer is exactly predictable for each candidate
input format and reports which one the device produced.

Exact probe (input rounding)
    ``v = 1 + 2**-8 + 2**-11 + 2**-20`` needs 20 mantissa bits: exact in fp32,
    not in a 10-bit (TF32 / fp16) or 7-bit (bf16) mantissa. With ``A[:, 0] = v``,
    ``B[0, :] = 1`` and every other entry zero, every other product of the dot
    product is exactly 0, so the accumulator cannot add error and ``C[i, j]``
    depends only on how the inputs were rounded:

    ========================  ======================  ==================
    Effective input format    ``C[0, 0]``             Error vs exact
    ========================  ======================  ==================
    fp32                      1.0043954849243164      0
    TF32 / fp16 (10 bits)     1.0048828125            4.87e-4
    bf16 (7 bits)             1.0078125               3.42e-3
    ========================  ======================  ==================

    Values for round-to-nearest-even. Truncating hardware would give
    1.00390625 (10 bits) and 1.0 (7 bits); both are accepted and recorded as
    ``rounding="truncate"`` in the evidence.

Exponent-range probe (TF32 vs fp16)
    TF32 and fp16 share a 10-bit mantissa, so the exact probe cannot separate
    them. The same probe with ``A`` scaled by ``2**-20`` makes ``v * 2**-20``
    subnormal in fp16 (spacing ``2**-24``), which rounds it to exactly
    ``2**-20`` (or 0 with flush-to-zero), while TF32 and bf16 keep fp32's
    exponent range and give their rounded ``v`` times ``2**-20``.

Statistical probe (cross-check)
    A seeded 512x512 random matmul compared with an fp64 reference on the CPU.
    The error ``max|C - C_ref| / max|C_ref|`` separates the formats by orders
    of magnitude (fp32 ~3.5e-7, 10-bit inputs ~2.7e-4, bf16 inputs ~2.4e-3 on
    CPU). It guards against a GEMM kernel taking a special path for the sparse
    exact-probe matrix that a dense model matmul would not take: if the two
    probes disagree the result is ``"inconsistent"``.

Not covered: reduced-precision accumulation (for example split-K partial sums
kept in a half type). Detecting it needs a different construction and is a
follow-up; this module measures the effective *input* format only.

Example::

    import torch
    from torchbridge.testing.precision_probe import probe_matmul_precision

    r = probe_matmul_precision(torch.device("cuda"), requested=torch.float32)
    r.effective          # "tf32" when TF32 is enabled on Ampere or newer
    r.evidence["exact"]  # {"observed": 1.0048828125, "expected_fp32": ...}
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "PrecisionProbeResult",
    "classify_exact",
    "classify_statistical",
    "probe_matmul_precision",
]

MatmulFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

# ---------------------------------------------------------------------------
# Probe constants (all exact in fp64 and fp32)
# ---------------------------------------------------------------------------

#: Probe value: needs 20 mantissa bits, so it is exact in fp32 only.
PROBE_VALUE = 1 + 2**-8 + 2**-11 + 2**-20
#: Scale that pushes the probe value into fp16's subnormal range.
EXPONENT_SCALE = 2**-20

_TEN_BIT_RNE = 1 + 2**-8 + 2**-10  # 1.0048828125
_TEN_BIT_TRUNC = 1 + 2**-8  # 1.00390625
_BF16_RNE = 1 + 2**-7  # 1.0078125
_BF16_TRUNC = 1.0
_FP16_SUBNORMAL = 2**-20  # v * 2**-20 rounded to fp16's 2**-24 spacing

# (format, rounding) -> (exact probe C[0,0], exponent probe C[0,0])
_SIGNATURES: dict[tuple[str, str], tuple[float, float]] = {
    ("fp32", "exact"): (PROBE_VALUE, PROBE_VALUE * EXPONENT_SCALE),
    ("tf32", "nearest"): (_TEN_BIT_RNE, _TEN_BIT_RNE * EXPONENT_SCALE),
    ("tf32", "truncate"): (_TEN_BIT_TRUNC, _TEN_BIT_TRUNC * EXPONENT_SCALE),
    ("fp16", "nearest"): (_TEN_BIT_RNE, _FP16_SUBNORMAL),
    ("fp16", "truncate"): (_TEN_BIT_TRUNC, _FP16_SUBNORMAL),
    ("fp16", "nearest_ftz"): (_TEN_BIT_RNE, 0.0),
    ("fp16", "truncate_ftz"): (_TEN_BIT_TRUNC, 0.0),
    ("bf16", "nearest"): (_BF16_RNE, _BF16_RNE * EXPONENT_SCALE),
    ("bf16", "truncate"): (_BF16_TRUNC, _BF16_TRUNC * EXPONENT_SCALE),
}

# Statistical probe: upper bounds on max|C - C_ref| / max|C_ref| per mantissa
# group. Boundaries sit near the geometric mean of neighbouring measured
# values (fp32 3.5e-7 | 10-bit 2.7e-4..4.4e-4 | bf16 2.4e-3..3.3e-3).
_STAT_BANDS: tuple[tuple[str, float], ...] = (
    ("fp32", 1e-5),
    ("10bit", 1e-3),
    ("bf16", 3e-2),
)
_MANTISSA_GROUP = {"fp32": "fp32", "tf32": "10bit", "fp16": "10bit", "bf16": "bf16"}

_REQUESTED_TO_FORMAT = {
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
}

STAT_SIZE = 512
STAT_SEED = 0


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrecisionProbeResult:
    """Outcome of :func:`probe_matmul_precision`.

    Attributes:
        requested: The requested dtype name, e.g. ``"float32"``.
        effective: Effective matmul input format: ``"fp32"``, ``"tf32"``,
            ``"fp16"``, ``"bf16"``, ``"unknown"`` (the exact probe matched no
            format) or ``"inconsistent"`` (the exact and statistical probes
            disagree).
        evidence: Raw numbers behind the verdict, keyed by probe
            (``"exact"``, ``"exponent"``, ``"statistical"``).
    """

    requested: str
    effective: str
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def expected(self) -> str:
        """Input format implied by the requested dtype."""
        return _REQUESTED_TO_FORMAT[getattr(torch, self.requested)]

    @property
    def matches_requested(self) -> bool:
        """True when the device used the format the requested dtype implies."""
        return self.effective == self.expected

    def to_dict(self) -> dict[str, Any]:
        """Serialisable form, suitable for a trace env block."""
        return {
            "requested": self.requested,
            "effective_matmul_inputs": self.effective,
            "evidence": self.evidence,
        }


# ---------------------------------------------------------------------------
# Classifiers (pure functions)
# ---------------------------------------------------------------------------


def classify_exact(observed: float, observed_scaled: float) -> tuple[str, str]:
    """Classify the exact and exponent-range probe outputs.

    Args:
        observed: ``C[0, 0]`` of the exact probe.
        observed_scaled: ``C[0, 0]`` of the probe with ``A`` scaled by
            ``2**-20``.

    Returns:
        ``(format, rounding)``; ``("unknown", "none")`` if the pair matches
        no known format.
    """
    for (fmt, rounding), (exact, scaled) in _SIGNATURES.items():
        if observed == exact and observed_scaled == scaled:
            return fmt, rounding
    return "unknown", "none"


def classify_statistical(max_rel_error: float) -> str:
    """Map the statistical probe error to a mantissa group.

    Returns ``"fp32"``, ``"10bit"`` (TF32 or fp16), ``"bf16"`` or
    ``"unknown"`` (error too large or not finite).
    """
    if not max_rel_error == max_rel_error:  # NaN
        return "unknown"
    for group, bound in _STAT_BANDS:
        if max_rel_error < bound:
            return group
    return "unknown"


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def _exact_probe(
    device: torch.device,
    dtype: torch.dtype,
    matmul: MatmulFn,
    scale: float,
    n: int,
) -> tuple[float, bool]:
    """Return ``(C[0, 0], all entries equal)`` for the sparse exact probe."""
    a = torch.zeros(n, n, dtype=torch.float64)
    b = torch.zeros(n, n, dtype=torch.float64)
    a[:, 0] = PROBE_VALUE * scale
    b[0, :] = 1.0
    # fp64 -> fp32 is exact for the probe value; the cast to ``dtype`` is the
    # storage rounding a half-precision request implies.
    a_dev = a.to(torch.float32).to(dtype).to(device)
    b_dev = b.to(torch.float32).to(dtype).to(device)
    c = matmul(a_dev, b_dev).to("cpu", torch.float64)
    first = float(c[0, 0])
    uniform = bool(torch.all(c == first))
    return first, uniform


def _statistical_probe(
    device: torch.device, dtype: torch.dtype, matmul: MatmulFn
) -> float:
    """Max relative error of a seeded random matmul against fp64."""
    gen = torch.Generator().manual_seed(STAT_SEED)
    a = torch.randn(STAT_SIZE, STAT_SIZE, generator=gen)
    b = torch.randn(STAT_SIZE, STAT_SIZE, generator=gen)
    ref = a.double() @ b.double()
    c = matmul(a.to(dtype).to(device), b.to(dtype).to(device))
    c64 = c.to("cpu", torch.float64)
    return float((c64 - ref).abs().max() / ref.abs().max())


def probe_matmul_precision(
    device: torch.device | str,
    requested: torch.dtype = torch.float32,
    *,
    matmul_fn: MatmulFn | None = None,
    statistical: bool = True,
    size: int = 64,
) -> PrecisionProbeResult:
    """Measure the matmul input format ``device`` actually uses.

    Run it on the same device, in the same process and with the same
    precision flags as the workload it describes: the result reflects the
    flags in effect at call time.

    Args:
        device: Target device.
        requested: Requested matmul dtype; one of ``torch.float32``,
            ``torch.float16``, ``torch.bfloat16``.
        matmul_fn: Matmul to probe, ``torch.matmul`` by default. Injectable
            so a wrapped or compiled matmul can be probed (and for tests).
        statistical: Also run the 512x512 random cross-check.
        size: Side of the sparse exact-probe matrices.

    Returns:
        A :class:`PrecisionProbeResult`. A mismatch between the requested and
        effective format is also logged as a warning.

    Raises:
        ValueError: If ``requested`` is not a supported dtype or ``size < 1``.
    """
    if requested not in _REQUESTED_TO_FORMAT:
        raise ValueError(
            f"requested must be one of {sorted(str(d) for d in _REQUESTED_TO_FORMAT)}, "
            f"got {requested}"
        )
    if size < 1:
        raise ValueError(f"size must be >= 1, got {size}")
    dev = torch.device(device)
    matmul: MatmulFn = matmul_fn if matmul_fn is not None else torch.matmul

    observed, uniform = _exact_probe(dev, requested, matmul, 1.0, size)
    observed_scaled, uniform_scaled = _exact_probe(
        dev, requested, matmul, EXPONENT_SCALE, size
    )
    fmt, rounding = classify_exact(observed, observed_scaled)
    if not (uniform and uniform_scaled):
        # Every C[i, j] has the same exact answer; differing entries mean the
        # kernel is not computing what the construction assumes.
        fmt, rounding = "unknown", "none"

    evidence: dict[str, Any] = {
        "exact": {
            "observed": observed,
            "expected_fp32": PROBE_VALUE,
            "uniform": uniform,
            "match": fmt,
            "rounding": rounding,
        },
        "exponent": {
            "observed": observed_scaled,
            "expected_fp32": PROBE_VALUE * EXPONENT_SCALE,
            "expected_fp16": _FP16_SUBNORMAL,
            "uniform": uniform_scaled,
        },
    }

    effective = fmt
    if statistical:
        rel_err = _statistical_probe(dev, requested, matmul)
        group = classify_statistical(rel_err)
        evidence["statistical"] = {
            "max_rel_error": rel_err,
            "class": group,
            "size": STAT_SIZE,
            "seed": STAT_SEED,
        }
        if fmt != "unknown" and _MANTISSA_GROUP[fmt] != group:
            effective = "inconsistent"

    result = PrecisionProbeResult(
        requested=str(requested).removeprefix("torch."),
        effective=effective,
        evidence=evidence,
    )
    if not result.matches_requested:
        logger.warning(
            "Matmul precision probe on %s: requested %s (%s inputs) but the "
            "device computed with %s inputs; evidence=%s",
            dev,
            result.requested,
            result.expected,
            effective,
            evidence,
        )
    return result
