# SPDX-License-Identifier: Apache-2.0
"""
Survival curves of "no token mismatch yet" across prompts.

For one device pair, each prompt contributes one record ``(time, event)``:

* ``event = True``, ``time = t*``: the first step whose greedy tokens differ
  between the two devices is ``t*`` (steps count from 1).
* ``event = False``, ``time = T_obs``: no mismatch in the ``T_obs`` observed
  steps. ``T_obs`` is ``T_max``, or the step at which both devices emitted
  EOS together. The prompt is right-censored at ``T_obs``.

One device emitting EOS while the other does not is a mismatch at that step,
since the tokens differ. ``survival_record`` turns per-step top-1 agreement
(``drift_metrics.top1_agree``) and the EOS steps into a record with these
rules; ``mismatch_survival`` only consumes the records, so any producer that
follows them can feed it.

Estimator. Kaplan-Meier over the integer step grid ``t = 1..T_max``::

    S(t) = prod_{j <= t} (1 - d_j / n_j)

``d_j`` is the number of mismatches at step ``j`` and ``n_j`` the number of
prompts still at risk just before ``j``: not yet mismatched and not censored
before ``j``. A prompt censored at step ``j`` is still at risk at ``j`` (the
usual convention for a tie between a censoring and an event). Steps with
``n_j = 0`` leave ``S`` unchanged. When no prompt is censored before
``T_max`` this is the plain fraction of prompts with ``time > t``.

Bands. Pointwise percentile bootstrap: resample prompts with replacement
(``n_boot`` times, ``numpy.random.default_rng(seed)``), recompute ``S(t)`` on
the full grid for each resample, take the ``(1 - level) / 2`` and
``(1 + level) / 2`` quantiles per step. The prompt is the unit, as in the
other drift statistics. Greenwood's standard error is returned as a
cross-check only.

Median time to first mismatch: the smallest ``t`` with ``S(t) <= 0.5``, or
``None`` ("> T_max") when ``S`` never gets there. Its bootstrap interval uses
the same resamples.

Plotting stays out of the library: the curve is returned as arrays.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_N_BOOT = 10_000
DEFAULT_LEVEL = 0.95
DEFAULT_SUMMARY_STEPS = (32, 64, 128)

# Upper bound on the size of one block of bootstrap weights (block x n and
# block x T_max), so a large bootstrap does not allocate everything at once.
_BOOT_BLOCK_ELEMS = 1 << 22


@dataclass(frozen=True)
class SurvivalCurve:
    """Kaplan-Meier curve of P(no token mismatch by step t) for one pair.

    Arrays are aligned with ``t = 1..t_max``.

    Attributes:
        t: Steps ``1..t_max``.
        s: Kaplan-Meier estimate ``S(t)``.
        low: Lower pointwise bootstrap bound.
        high: Upper pointwise bootstrap bound.
        greenwood_se: Greenwood standard error of ``S(t)``. NaN from the
            first step where every prompt at risk mismatched (``S = 0``),
            where the formula divides by zero.
        n_at_risk: ``n_j``, prompts at risk just before each step.
        n_events: ``d_j``, mismatches at each step.
        n_censored: Prompts censored at each step.
        median_time: Smallest ``t`` with ``S(t) <= 0.5``, or None.
        median_low: Lower bootstrap bound of the median, or None when it is
            beyond ``t_max``.
        median_high: Upper bootstrap bound of the median, or None when it is
            beyond ``t_max``.
        n_prompts: Number of records.
        t_max: Last step of the grid.
        n_boot: Number of bootstrap resamples.
        seed: Seed of the resampling.
        level: Coverage of the bands.
        label: Device pair name, if given.
    """

    t: np.ndarray
    s: np.ndarray
    low: np.ndarray
    high: np.ndarray
    greenwood_se: np.ndarray
    n_at_risk: np.ndarray
    n_events: np.ndarray
    n_censored: np.ndarray
    median_time: int | None
    median_low: float | None
    median_high: float | None
    n_prompts: int
    t_max: int
    n_boot: int
    seed: int
    level: float
    label: str = ""

    def at(self, step: int) -> tuple[float, float, float]:
        """``(S, low, high)`` at ``step`` (1-based, at most ``t_max``)."""
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
            raise TypeError(f"step must be an int, got {type(step).__name__}")
        if not 1 <= step <= self.t_max:
            raise ValueError(f"step must be in 1..{self.t_max}, got {step}")
        i = int(step) - 1
        return float(self.s[i]), float(self.low[i]), float(self.high[i])

    def summary(
        self, steps: Iterable[int] = DEFAULT_SUMMARY_STEPS
    ) -> dict[int, tuple[float, float, float]]:
        """``at(step)`` for each of ``steps`` that lies within ``1..t_max``."""
        return {int(k): self.at(k) for k in steps if 1 <= k <= self.t_max}


def survival_record(
    agree: Sequence[bool] | np.ndarray,
    eos_step_a: int | None = None,
    eos_step_b: int | None = None,
) -> tuple[int, bool]:
    """``(time, event)`` for one prompt from per-step top-1 agreement.

    Steps count from 1: ``agree[k - 1]`` is step ``k``. The generation is
    observed for ``len(agree)`` steps unless it ends earlier.

    Rules, applied in step order:

    * The first step with ``agree == False`` is a mismatch.
    * A step where exactly one device emits EOS (``eos_step_a`` and
      ``eos_step_b`` are the steps at which each device emitted EOS, or None)
      is a mismatch, even if ``agree`` says otherwise.
    * A step where both devices emit EOS, with no mismatch before it, ends
      the generation: censored at that step. ``agree`` must be True there
      (both emitted the same token); otherwise ``ValueError``.
    * Otherwise censored at ``len(agree)``.

    Args:
        agree: Per-step top-1 agreement, one entry per observed step.
        eos_step_a: Step at which device A emitted EOS, or None.
        eos_step_b: Step at which device B emitted EOS, or None.
    """
    a = np.asarray(agree)
    if a.ndim != 1:
        raise ValueError(f"agree must be 1-D, got shape {a.shape}")
    if a.size == 0:
        raise ValueError("agree is empty")
    if a.dtype != np.bool_:
        raise TypeError(f"agree must be boolean, got dtype {a.dtype}")
    t_obs = int(a.size)
    for name, e in (("eos_step_a", eos_step_a), ("eos_step_b", eos_step_b)):
        if e is None:
            continue
        if isinstance(e, bool) or not isinstance(e, (int, np.integer)):
            raise TypeError(f"{name} must be an int or None, got {type(e).__name__}")
        if not 1 <= e <= t_obs:
            raise ValueError(f"{name} must be in 1..{t_obs}, got {e}")

    disagree = np.flatnonzero(~a)
    first_disagree = int(disagree[0]) + 1 if disagree.size else None

    # The first EOS step of either device, and whether both ended there.
    eos = [e for e in (eos_step_a, eos_step_b) if e is not None]
    first_eos = int(min(eos)) if eos else None
    both_end = (
        eos_step_a is not None and eos_step_b is not None and eos_step_a == eos_step_b
    )

    if first_disagree is not None and (first_eos is None or first_disagree < first_eos):
        return first_disagree, True
    if first_eos is not None:
        if both_end:
            # Both emitted the same token (EOS), so ``agree`` must say so.
            if first_disagree == first_eos:
                raise ValueError(
                    f"both devices emitted EOS at step {first_eos}, but agree "
                    f"is False there"
                )
            return first_eos, False
        return first_eos, True
    return t_obs, False


def _check_records(
    times: Sequence[int] | np.ndarray,
    events: Sequence[bool] | np.ndarray,
    t_max: int,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(t_max, bool) or not isinstance(t_max, (int, np.integer)):
        raise TypeError(f"t_max must be an int, got {type(t_max).__name__}")
    if t_max < 1:
        raise ValueError(f"t_max must be at least 1, got {t_max}")
    t_arr = np.asarray(times)
    e_arr = np.asarray(events)
    if t_arr.ndim != 1 or e_arr.ndim != 1:
        raise ValueError(
            f"times and events must be 1-D, got shapes {t_arr.shape} and {e_arr.shape}"
        )
    if t_arr.size != e_arr.size:
        raise ValueError(
            f"times and events differ in length: {t_arr.size} vs {e_arr.size}"
        )
    if t_arr.size == 0:
        raise ValueError("no records")
    if not np.issubdtype(t_arr.dtype, np.integer):
        raise TypeError(f"times must be integers, got dtype {t_arr.dtype}")
    if e_arr.dtype != np.bool_:
        raise TypeError(f"events must be boolean, got dtype {e_arr.dtype}")
    if t_arr.min() < 1 or t_arr.max() > t_max:
        raise ValueError(
            f"times must be in 1..{t_max}, got range {t_arr.min()}..{t_arr.max()}"
        )
    return t_arr.astype(np.int64), e_arr


def _km_from_counts(n_risk: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Kaplan-Meier product along the last axis; steps with ``n = 0`` add 1."""
    safe_n = np.where(n_risk > 0, n_risk, 1)
    factor = np.where(n_risk > 0, 1.0 - d / safe_n, 1.0)
    return np.cumprod(factor, axis=-1)


def _median_from_s(s: np.ndarray, t_max: int) -> np.ndarray:
    """First step with ``S <= 0.5`` along the last axis; ``t_max + 1`` if none."""
    hit = s <= 0.5
    first = np.argmax(hit, axis=-1) + 1
    return np.where(hit.any(axis=-1), first, t_max + 1)


def mismatch_survival(
    times: Sequence[int] | np.ndarray,
    events: Sequence[bool] | np.ndarray,
    t_max: int,
    n_boot: int = DEFAULT_N_BOOT,
    level: float = DEFAULT_LEVEL,
    seed: int = 0,
    label: str = "",
) -> SurvivalCurve:
    """Kaplan-Meier curve of P(no token mismatch by step t) with bootstrap bands.

    Args:
        times: Per prompt, the first mismatch step (``event`` True) or the
            last observed step (``event`` False). Integers in ``1..t_max``.
        events: Per prompt, True for a mismatch, False for censored.
        t_max: Last step of the grid.
        n_boot: Number of bootstrap resamples of the prompts.
        level: Coverage of the pointwise bands, in (0, 1).
        seed: Seed for ``numpy.random.default_rng``; recorded in the output.
        label: Device pair name, stored on the curve.
    """
    t_arr, e_arr = _check_records(times, events, t_max)
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)):
        raise TypeError(f"n_boot must be an int, got {type(n_boot).__name__}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be at least 1, got {n_boot}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")

    n = int(t_arr.size)
    grid = np.arange(1, t_max + 1, dtype=np.int64)
    # Per prompt and step: at risk (time >= t) and mismatch at t.
    at_risk = (t_arr[:, None] >= grid[None, :]).astype(np.float64)
    is_event = ((t_arr[:, None] == grid[None, :]) & e_arr[:, None]).astype(np.float64)
    is_cens = ((t_arr[:, None] == grid[None, :]) & ~e_arr[:, None]).astype(np.int64)

    n_risk = at_risk.sum(axis=0)
    d = is_event.sum(axis=0)
    s = _km_from_counts(n_risk, d)

    # Greenwood: Var S(t) = S(t)^2 * sum_{j <= t} d_j / (n_j (n_j - d_j)).
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(d > 0, d / (n_risk * (n_risk - d)), 0.0)
    cum = np.cumsum(term)
    with np.errstate(invalid="ignore"):
        greenwood = np.where(np.isfinite(cum), s * np.sqrt(cum), np.nan)

    median_idx = int(_median_from_s(s, t_max))
    median_time = median_idx if median_idx <= t_max else None

    # Bootstrap: each resample is a vector of prompt multiplicities w, so
    # its counts are w @ at_risk and w @ is_event.
    rng = np.random.default_rng(seed)
    block = max(1, _BOOT_BLOCK_ELEMS // max(n, t_max))
    s_boot = np.empty((n_boot, t_max), dtype=np.float64)
    for start in range(0, n_boot, block):
        stop = min(start + block, n_boot)
        b = stop - start
        idx = rng.integers(0, n, size=(b, n))
        w = np.zeros((b, n), dtype=np.float64)
        np.add.at(w, (np.arange(b)[:, None], idx), 1.0)
        s_boot[start:stop] = _km_from_counts(w @ at_risk, w @ is_event)

    q = [(1.0 - level) / 2.0, (1.0 + level) / 2.0]
    low, high = np.quantile(s_boot, q, axis=0)

    med_boot = _median_from_s(s_boot, t_max).astype(np.float64)
    med_q = np.quantile(med_boot, q)
    median_low = float(med_q[0]) if med_q[0] <= t_max else None
    median_high = float(med_q[1]) if med_q[1] <= t_max else None

    return SurvivalCurve(
        t=grid,
        s=s,
        low=low,
        high=high,
        greenwood_se=greenwood,
        n_at_risk=n_risk.astype(np.int64),
        n_events=d.astype(np.int64),
        n_censored=is_cens.sum(axis=0),
        median_time=median_time,
        median_low=median_low,
        median_high=median_high,
        n_prompts=n,
        t_max=int(t_max),
        n_boot=int(n_boot),
        seed=int(seed),
        level=float(level),
        label=label,
    )


def mismatch_survival_by_pair(
    records: Mapping[
        str, tuple[Sequence[int] | np.ndarray, Sequence[bool] | np.ndarray]
    ],
    t_max: int,
    n_boot: int = DEFAULT_N_BOOT,
    level: float = DEFAULT_LEVEL,
    seed: int = 0,
) -> dict[str, SurvivalCurve]:
    """One ``mismatch_survival`` curve per device pair.

    ``records`` maps a pair name (e.g. ``"A10G-vs-L4"``, or the within-SKU
    floor pair) to its ``(times, events)``. Every pair uses the same grid,
    ``n_boot``, ``level`` and ``seed``, so the curves can share one set of
    axes.
    """
    return {
        name: mismatch_survival(
            times, events, t_max, n_boot=n_boot, level=level, seed=seed, label=name
        )
        for name, (times, events) in records.items()
    }
