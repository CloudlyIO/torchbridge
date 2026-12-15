# SPDX-License-Identifier: Apache-2.0
"""
Per-step drift metrics between two logit vectors.

Compares the logits one device produced at one decode step against a
reference (another device, or an fp64 run). Every metric is computed in
float64 from upcast inputs, so the measurement adds no rounding of its own
at the precision being studied.

Metrics:

* ``d_abs``     L-inf difference. Kept for continuity with the old traces;
                its size depends on the format's step size, so it is not a
                headline number.
* ``d_rel``     ``d_abs`` divided by the reference's L-inf norm.
* ``d_ulp``     per-element difference in units in the last place (ULP) of
                the larger magnitude at the compute dtype; max and median.
* ``d_ulp_at_max``  ``d_abs`` in ULPs of the largest |logit| of either side.
                ``d_ulp_max`` is dominated by logits near zero, whose ULP is
                tiny; this one measures the difference on the scale of the
                logits that decide the token.
* ``d_topk``    L-inf restricted to the reference's top-k tokens (k = 10).
* ``kl``, ``js`` KL(P_ref || P_x) and Jensen-Shannon divergence of the
                softmax distributions, in nats.
* ``cosine``    cosine similarity, clamped to [-1, 1].
* ``top1_agree``, ``top5_overlap``  token-level agreement.
* ``ref_margin``  reference top-1 minus top-2 logit, so a token flip can be
                classed as a near-tie or a confident flip.
* ``ref_max_abs``, ``x_max_abs``  max |logit| on each side, to test whether
                spikes follow the logit magnitude crossing a power of two.

ULP definition: ``ulp(v)`` is the gap from ``|v|`` to the next larger value
in the format, i.e. ``eps * 2**floor(log2|v|)`` for normal values and the
smallest subnormal below the normal range. This is the same quantity as
``numpy.spacing(|v|)``. At an exact power of two the gap below is half the
gap above, so a one-ULP step *downward* from a power of two measures 0.5.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch

DEFAULT_TOPK = 10

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

# ln 2 from the same log1p kernel used in kl_js, so the two cancel exactly.
_LN2 = float(torch.log1p(torch.tensor(1.0, dtype=torch.float64)))


@dataclass(frozen=True)
class StepMetrics:
    """All drift metrics for one decode step. Values are Python floats/ints."""

    d_abs: float
    d_rel: float
    d_ulp_max: float
    d_ulp_median: float
    d_ulp_at_max: float
    d_topk: float
    kl: float
    js: float
    cosine: float
    top1_agree: bool
    top5_overlap: float
    ref_margin: float
    ref_max_abs: float
    x_max_abs: float
    finite: bool
    compute_dtype: str
    topk: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_vector(t: torch.Tensor, name: str) -> torch.Tensor:
    """Return ``t`` as a 1-D float64 vector over the vocabulary.

    Accepts ``[vocab]`` or ``[1, vocab]``. Anything else is refused rather than
    flattened, because flattening a batch would mix tokens from different
    sequences into one L-inf.
    """
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if not t.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor, got {t.dtype}")
    if t.dim() == 2 and t.shape[0] == 1:
        t = t[0]
    if t.dim() != 1:
        raise ValueError(
            f"{name} must have shape [vocab] or [1, vocab], got {tuple(t.shape)}"
        )
    if t.numel() == 0:
        raise ValueError(f"{name} is empty")
    return t.detach().to(device="cpu", dtype=torch.float64)


def _check_pair(
    x: torch.Tensor, ref: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    xv = _as_vector(x, "x")
    rv = _as_vector(ref, "ref")
    if xv.shape != rv.shape:
        raise ValueError(
            f"vocab size differs: x {tuple(xv.shape)} vs ref {tuple(rv.shape)}"
        )
    return xv, rv


def ulp(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Gap above ``|values|`` in ``dtype``, returned as float64.

    ``values`` are first rounded to ``dtype`` (the format the numbers live in),
    then the spacing is computed exactly from the exponent. Non-finite inputs
    give NaN.
    """
    if dtype not in _FLOAT_DTYPES:
        raise ValueError(f"unsupported dtype for ulp: {dtype}")
    fi = torch.finfo(dtype)
    mag = values.detach().to("cpu").to(dtype).abs().to(torch.float64)
    # frexp: mag = m * 2**e with m in [0.5, 1), so floor(log2 mag) = e - 1.
    _, e = torch.frexp(mag)
    spacing = torch.ldexp(torch.full_like(mag, fi.eps), (e - 1).to(torch.int64))
    smallest = fi.tiny * fi.eps  # spacing in the subnormal range
    spacing = torch.clamp(spacing, min=smallest)
    spacing = torch.where(mag == 0, torch.full_like(mag, smallest), spacing)
    return torch.where(torch.isfinite(mag), spacing, torch.full_like(mag, math.nan))


def d_abs(x: torch.Tensor, ref: torch.Tensor) -> float:
    xv, rv = _check_pair(x, ref)
    return float((xv - rv).abs().max())


def d_rel(x: torch.Tensor, ref: torch.Tensor) -> float:
    """``d_abs`` divided by ``max|ref|``. 0/0 is 0; n/0 is inf."""
    xv, rv = _check_pair(x, ref)
    num = float((xv - rv).abs().max())
    den = float(rv.abs().max())
    if den == 0.0:
        return 0.0 if num == 0.0 else math.inf
    return num / den


def d_ulp(
    x: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype
) -> tuple[float, float]:
    """(max, median) of ``|x - ref| / ulp(max(|x|, |ref|))`` at ``dtype``."""
    xv, rv = _check_pair(x, ref)
    larger = torch.maximum(xv.abs(), rv.abs())
    per_elem = (xv - rv).abs() / ulp(larger, dtype)
    return float(per_elem.max()), float(per_elem.median())


def d_ulp_at_max(x: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype) -> float:
    """``d_abs`` divided by the ULP of ``max(max|x|, max|ref|)`` at ``dtype``."""
    xv, rv = _check_pair(x, ref)
    top = torch.maximum(xv.abs().max(), rv.abs().max()).reshape(1)
    return float((xv - rv).abs().max() / ulp(top, dtype)[0])


def d_topk(x: torch.Tensor, ref: torch.Tensor, k: int = DEFAULT_TOPK) -> float:
    """L-inf difference over the reference's top-k token ids."""
    xv, rv = _check_pair(x, ref)
    k = min(k, rv.numel())
    idx = torch.topk(rv, k).indices
    return float((xv[idx] - rv[idx]).abs().max())


def kl_js(x: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """(KL(P_ref || P_x), JS(P_ref, P_x)) in nats, computed in float64.

    Rounding can leave a true zero a hair below 0; both are clamped at 0.
    """
    xv, rv = _check_pair(x, ref)
    log_q = torch.log_softmax(xv, dim=0)
    log_p = torch.log_softmax(rv, dim=0)
    p = log_p.exp()
    q = log_q.exp()
    kl = float((p * (log_p - log_q)).sum())
    # log M = log((P + Q) / 2), written so that P == Q gives log M == log P
    # exactly (log1p(exp(0)) - ln2 cancels bit-for-bit); logaddexp(a, a) - ln2
    # leaves ~1e-17 of rounding, and identical inputs must score exactly 0.
    hi = torch.maximum(log_p, log_q)
    log_m = hi + (torch.log1p(torch.exp(-(log_p - log_q).abs())) - _LN2)
    js = 0.5 * float((p * (log_p - log_m)).sum()) + 0.5 * float(
        (q * (log_q - log_m)).sum()
    )
    return max(kl, 0.0), max(js, 0.0)


def cosine(x: torch.Tensor, ref: torch.Tensor) -> float:
    """Cosine similarity in float64, clamped to [-1, 1]. Zero vectors give NaN."""
    xv, rv = _check_pair(x, ref)
    nx = float(torch.linalg.vector_norm(xv))
    nr = float(torch.linalg.vector_norm(rv))
    if nx == 0.0 or nr == 0.0:
        return math.nan
    c = float(torch.dot(xv, rv)) / (nx * nr)
    return max(-1.0, min(1.0, c))


def top1_agree(x: torch.Tensor, ref: torch.Tensor) -> bool:
    xv, rv = _check_pair(x, ref)
    return int(xv.argmax()) == int(rv.argmax())


def topk_overlap(x: torch.Tensor, ref: torch.Tensor, k: int = 5) -> float:
    """Fraction of the reference's top-k ids that are also in x's top-k."""
    xv, rv = _check_pair(x, ref)
    k = min(k, rv.numel())
    a = set(torch.topk(xv, k).indices.tolist())
    b = set(torch.topk(rv, k).indices.tolist())
    return len(a & b) / k


def margin(logits: torch.Tensor) -> float:
    """Top-1 minus top-2 logit. A vocabulary of one has no runner-up: inf."""
    v = _as_vector(logits, "logits")
    if v.numel() < 2:
        return math.inf
    top2 = torch.topk(v, 2).values
    return float(top2[0] - top2[1])


def step_metrics(
    x: torch.Tensor,
    ref: torch.Tensor,
    compute_dtype: torch.dtype,
    k: int = DEFAULT_TOPK,
) -> StepMetrics:
    """Every drift metric for one step.

    Args:
        x: Logits from the device under test, ``[vocab]`` or ``[1, vocab]``.
        ref: Reference logits for the same step and the same input tokens.
        compute_dtype: The dtype the device computed in; sets the ULP unit.
        k: Top-k size for ``d_topk``.
    """
    xv, rv = _check_pair(x, ref)
    finite = bool(torch.isfinite(xv).all() and torch.isfinite(rv).all())
    if not finite:
        nan = math.nan
        return StepMetrics(
            d_abs=nan,
            d_rel=nan,
            d_ulp_max=nan,
            d_ulp_median=nan,
            d_ulp_at_max=nan,
            d_topk=nan,
            kl=nan,
            js=nan,
            cosine=nan,
            top1_agree=False,
            top5_overlap=nan,
            ref_margin=nan,
            ref_max_abs=nan,
            x_max_abs=nan,
            finite=False,
            compute_dtype=str(compute_dtype).replace("torch.", ""),
            topk=k,
        )
    ulp_max, ulp_med = d_ulp(xv, rv, compute_dtype)
    kl, js = kl_js(xv, rv)
    return StepMetrics(
        d_abs=d_abs(xv, rv),
        d_rel=d_rel(xv, rv),
        d_ulp_max=ulp_max,
        d_ulp_median=ulp_med,
        d_ulp_at_max=d_ulp_at_max(xv, rv, compute_dtype),
        d_topk=d_topk(xv, rv, k),
        kl=kl,
        js=js,
        cosine=cosine(xv, rv),
        top1_agree=top1_agree(xv, rv),
        top5_overlap=topk_overlap(xv, rv, 5),
        ref_margin=margin(rv),
        ref_max_abs=float(rv.abs().max()),
        x_max_abs=float(xv.abs().max()),
        finite=True,
        compute_dtype=str(compute_dtype).replace("torch.", ""),
        topk=k,
    )
