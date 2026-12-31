# SPDX-License-Identifier: Apache-2.0
"""
Paired binary outcomes between two devices: exact McNemar test and Holm.

Downstream checks (task correctness, code pass@1, JSON validity, exact match
of a function call) give one pass/fail outcome per prompt per device. The
same prompt runs on device A and device B, so the outcomes come in pairs and
must not be compared as two independent proportions.

Counts over ``n`` aligned prompts::

    n11  both correct          b    A correct, B wrong
    c    A wrong, B correct    n00  both wrong

Only the discordant prompts (``b``, ``c``) carry information about a device
difference. Under H0 (no device effect) each discordant prompt is equally
likely to fall in ``b`` or ``c``, so ``b ~ Binomial(b + c, 1/2)`` and the
two-sided exact p-value is::

    p = min(1, 2 * sum_{i=0}^{min(b, c)} C(b + c, i) / 2^(b + c))

The sum is done in exact integer arithmetic and converted to float once, so
there is no underflow at any count. The exact form is used at every count
(no cutoff to a chi-square approximation). If ``b + c = 0`` then ``p = 1``
and the result is flagged ``no_discordant``.

The continuity-corrected chi-square p-value, ``(|b - c| - 1)^2 / (b + c)``
on one degree of freedom, is returned alongside for readers who expect it.
It is not the reported p-value.

Every result carries the effect size: the accuracy difference
``(b - c) / n`` with a percentile bootstrap interval that resamples prompts,
plus the raw ``b``, ``c`` and ``n``.

``holm`` applies Holm's step-down adjustment to a family of raw p-values.
Which tests form the family is decided before the results are seen, not by
this module.

Standard library and numpy only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

DEFAULT_N_BOOT = 10_000
DEFAULT_LEVEL = 0.95

# Upper bound on the size of one block of resampled indices (n_boot x n),
# so a large bootstrap does not allocate everything at once.
_BOOT_BLOCK_ELEMS = 1 << 22


@dataclass(frozen=True)
class McNemarResult:
    """Exact McNemar test of paired outcomes on devices A and B.

    Attributes:
        n11: Prompts correct on both devices.
        b: Prompts correct on A and wrong on B.
        c: Prompts wrong on A and correct on B.
        n00: Prompts wrong on both devices.
        n: Number of prompts, ``n11 + b + c + n00``.
        p_exact: Two-sided exact binomial p-value (the reported one).
        p_chi2_cc: Continuity-corrected chi-square p-value (reference only;
            1.0 when there are no discordant prompts).
        no_discordant: True when ``b + c == 0``; ``p_exact`` is then 1.
        diff: Accuracy difference, accuracy on A minus accuracy on B,
            ``(b - c) / n``.
        diff_low: Lower end of the bootstrap interval of ``diff``.
        diff_high: Upper end of the bootstrap interval of ``diff``.
        n_boot: Number of bootstrap resamples.
        seed: Seed of the bootstrap.
        level: Coverage of the bootstrap interval.
    """

    n11: int
    b: int
    c: int
    n00: int
    n: int
    p_exact: float
    p_chi2_cc: float
    no_discordant: bool
    diff: float
    diff_low: float
    diff_high: float
    n_boot: int
    seed: int
    level: float


def mcnemar_p_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts.

    ``min(1, 2 * sum_{i=0}^{min(b, c)} C(b + c, i) / 2^(b + c))``, computed
    in integers. Returns 1.0 when ``b + c == 0``.
    """
    b, c = _count(b, "b"), _count(c, "c")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # C(n, i) built term by term: C(n, i + 1) = C(n, i) * (n - i) / (i + 1).
    term = 1
    tail = 1
    for i in range(k):
        term = term * (n - i) // (i + 1)
        tail += term
    return float(min(Fraction(1), Fraction(2 * tail, 1 << n)))


def mcnemar_p_chi2_cc(b: int, c: int) -> float:
    """Continuity-corrected McNemar chi-square p-value (1 degree of freedom).

    Statistic ``(|b - c| - 1)^2 / (b + c)``, p-value ``erfc(sqrt(stat / 2))``.
    Returns 1.0 when ``b + c == 0``. For reference only; see ``mcnemar_p_exact``.
    """
    b, c = _count(b, "b"), _count(c, "c")
    n = b + c
    if n == 0:
        return 1.0
    stat = (abs(b - c) - 1) ** 2 / n
    return math.erfc(math.sqrt(stat / 2.0))


def mcnemar_exact(
    outcome_a: Sequence[bool] | np.ndarray,
    outcome_b: Sequence[bool] | np.ndarray,
    *,
    prompt_ids_a: Sequence[object] | None = None,
    prompt_ids_b: Sequence[object] | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    level: float = DEFAULT_LEVEL,
    seed: int = 0,
) -> McNemarResult:
    """Exact McNemar test with the accuracy difference and its bootstrap CI.

    Args:
        outcome_a: One boolean outcome per prompt on device A (True means
            correct). ``0``/``1`` integers are accepted; any other value is
            refused.
        outcome_b: Outcomes on device B, aligned with ``outcome_a``.
        prompt_ids_a: Optional prompt id of each entry of ``outcome_a``.
        prompt_ids_b: Optional prompt id of each entry of ``outcome_b``.
            When ids are given, both must be given and must be the same ids
            in the same order. A mismatch raises ``ValueError``; the outcomes
            are never realigned.
        n_boot: Number of bootstrap resamples of prompts for the interval
            of ``diff``.
        level: Coverage of the interval, in (0, 1).
        seed: Seed for ``numpy.random.default_rng``; recorded in the output.
    """
    a = _outcomes(outcome_a, "outcome_a")
    bb = _outcomes(outcome_b, "outcome_b")
    if a.size != bb.size:
        raise ValueError(f"outcome_a has {a.size} prompts but outcome_b has {bb.size}")
    _check_ids(prompt_ids_a, prompt_ids_b, a.size)
    if a.size == 0:
        raise ValueError("no prompts given")
    _check_boot_args(n_boot, level, seed)

    n11 = int(np.sum(a & bb))
    b = int(np.sum(a & ~bb))
    c = int(np.sum(~a & bb))
    n00 = int(np.sum(~a & ~bb))
    n = int(a.size)

    # Per-prompt difference in {-1, 0, 1}; its mean is (b - c) / n.
    d = a.astype(np.int8) - bb.astype(np.int8)
    low, high = _bootstrap_mean_ci(d, n_boot, level, seed)

    return McNemarResult(
        n11=n11,
        b=b,
        c=c,
        n00=n00,
        n=n,
        p_exact=mcnemar_p_exact(b, c),
        p_chi2_cc=mcnemar_p_chi2_cc(b, c),
        no_discordant=(b + c == 0),
        diff=(b - c) / n,
        diff_low=low,
        diff_high=high,
        n_boot=int(n_boot),
        seed=int(seed),
        level=float(level),
    )


def holm(pvalues: Sequence[float] | np.ndarray) -> list[float]:
    """Holm step-down adjusted p-values, in the input order.

    With the ``m`` raw p-values sorted ascending, ``p_(1) <= ... <= p_(m)``,
    the adjusted value of the ``k``-th is
    ``min(1, max_{j <= k} (m - j + 1) * p_(j))``. Every adjusted value is at
    least its raw value. An empty input gives an empty list.
    """
    p = np.asarray(pvalues, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"pvalues must be 1-D, got shape {p.shape}")
    if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("pvalues must all be finite and in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(p[idx])))
        adjusted[idx] = running
    return [float(x) for x in adjusted]


def _count(x: int, name: str) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(x).__name__}")
    if x < 0:
        raise ValueError(f"{name} must be non-negative, got {x}")
    return int(x)


def _outcomes(values: Sequence[bool] | np.ndarray, name: str) -> np.ndarray:
    """1-D boolean array; only booleans and the integers 0 and 1 pass."""
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of booleans")
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        return arr
    if arr.size == 0:
        return arr.astype(bool)
    if arr.dtype.kind not in "iu" or not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain booleans (or the integers 0 and 1) only")
    return arr.astype(bool)


def _check_ids(
    ids_a: Sequence[object] | None, ids_b: Sequence[object] | None, n: int
) -> None:
    if ids_a is None and ids_b is None:
        return
    if ids_a is None or ids_b is None:
        raise ValueError("give prompt ids for both devices or for neither")
    la, lb = list(ids_a), list(ids_b)
    if len(la) != n or len(lb) != n:
        raise ValueError(
            f"prompt id counts ({len(la)}, {len(lb)}) do not match the {n} outcomes"
        )
    for i, (x, y) in enumerate(zip(la, lb, strict=True)):
        if x != y:
            raise ValueError(
                f"prompt ids differ at position {i}: {x!r} vs {y!r}; the "
                "outcomes must be aligned by prompt id before the test"
            )


def _check_boot_args(n_boot: int, level: float, seed: int) -> None:
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)):
        raise TypeError(f"n_boot must be an int, got {type(n_boot).__name__}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be at least 1, got {n_boot}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")


def _bootstrap_mean_ci(
    d: np.ndarray, n_boot: int, level: float, seed: int
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of ``d``, resampling prompts."""
    rng = np.random.default_rng(seed)
    n = d.size
    block = max(1, _BOOT_BLOCK_ELEMS // n)
    means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, block):
        stop = min(start + block, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = d[idx].mean(axis=1, dtype=np.float64)
    low, high = np.quantile(means, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return float(low), float(high)
