# SPDX-License-Identifier: Apache-2.0
"""
Statistics over many drift trajectories: does the error grow with step?

Works on per-step ``d_rel`` values (``drift_metrics.d_rel`` /
``StepMetrics.d_rel``) grouped by prompt, together with the reference's
``max|logit|`` at each step (``StepMetrics.ref_max_abs``). Numpy only.

The unit of analysis is the prompt, not the step. Steps within one prompt
share their context (and, with a KV cache, the same stored keys and values),
so they are not independent observations; a regression pooled over all
(prompt, step) rows reports intervals that are too narrow when the steps are
correlated. Instead:

* **Per prompt.** Ordinary least squares of ``log d_rel(t)`` on
  ``t = 1..T`` gives an intercept ``a`` and a slope ``b`` per step.
* **Across prompts.** The median of the per-prompt ``b`` with a percentile
  bootstrap interval that resamples prompts (``bootstrap_median_ci``).

Zeros. ``d_rel = 0`` (bit-identical logits) has no logarithm, and a fixed
epsilon would make the slope depend on that constant. Each step has a
resolution floor set by the format instead::

    r_t = ulp(ref_max_abs_t, compute_dtype) / (2 * ref_max_abs_t)

i.e. half a ULP at the largest reference logit, relative to it. A step with
``d_rel(t) <= r_t`` (zero included) is *at the floor*: its value is replaced
by ``r_t`` before the log. So any value below the floor, 0.0 or otherwise,
gives the same fit, and no free constant is left.

* A prompt with every step at the floor is recorded as ``b = 0`` exactly,
  ``identical=True``, without fitting. It stays in the median: "no
  measurable difference at any step" is a valid no-growth observation.
* A prompt with any non-finite step (``d_rel`` NaN or inf, or a
  ``ref_max_abs`` that is not a finite positive number, e.g. an all-zero
  reference) is excluded from the slopes. It is counted and listed, never
  imputed.
* Sensitivity: the same slopes refitted with the at-floor steps dropped
  (keeping each remaining step's original ``t``), for prompts with at least
  ``MIN_SENSITIVITY_STEPS`` steps left, so a reader can see whether the floor
  rule drives the result.

The slope is only meaningful when both sides of every comparison received
the same input tokens at every step (teacher-forced, or a shared token
stream).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from torchbridge.testing.drift_metrics import ulp

DEFAULT_N_BOOT = 10_000
DEFAULT_LEVEL = 0.95
MIN_SENSITIVITY_STEPS = 10

# Upper bound on the size of one block of resampled indices (n_boot x n),
# so a large bootstrap does not allocate everything at once.
_BOOT_BLOCK_ELEMS = 1 << 22


@dataclass(frozen=True)
class PromptFit:
    """OLS fit of ``log d_rel(t) = a + b * t`` for one prompt.

    ``n_steps`` is the number of steps in the fit; ``n_clamped`` how many of
    them were at or below the resolution floor and replaced by it.
    ``identical`` is True when every step was at the floor, in which case
    ``b`` is exactly 0 and ``a`` is the mean of ``log r_t`` (not fitted).
    """

    a: float
    b: float
    n_steps: int
    n_clamped: int
    identical: bool


@dataclass(frozen=True)
class MedianCI:
    """Median of ``n`` values with a percentile bootstrap interval."""

    median: float
    low: float
    high: float
    n: int
    n_boot: int
    seed: int
    level: float


@dataclass(frozen=True)
class GrowthSlopes:
    """Per-prompt growth slopes for a set of prompts.

    Arrays in the first group are aligned with each other, one entry per
    prompt that was not excluded, in input order.

    Attributes:
        slopes: ``b`` per kept prompt (identical prompts contribute 0).
        intercepts: ``a`` per kept prompt.
        prompt_index: Input index of each kept prompt.
        identical: True where every step was at the resolution floor.
        clamped_frac: Fraction of each kept prompt's steps at the floor.
        n_identical: Number of identical prompts (included in ``slopes``).
        n_excluded: Number of prompts dropped for a non-finite step.
        excluded: Input indices of the dropped prompts.
        sensitivity_slopes: ``b`` refitted with at-floor steps dropped, for
            the kept prompts with at least ``MIN_SENSITIVITY_STEPS`` steps
            left.
        sensitivity_index: Input index of each sensitivity slope.
        n_prompts: Number of prompts given.
        compute_dtype: Dtype that set the resolution floor, e.g. "bfloat16".
    """

    slopes: np.ndarray
    intercepts: np.ndarray
    prompt_index: np.ndarray
    identical: np.ndarray
    clamped_frac: np.ndarray
    n_identical: int
    n_excluded: int
    excluded: tuple[int, ...]
    sensitivity_slopes: np.ndarray
    sensitivity_index: np.ndarray
    n_prompts: int
    compute_dtype: str

    def median_ci(
        self,
        n_boot: int = DEFAULT_N_BOOT,
        level: float = DEFAULT_LEVEL,
        seed: int = 0,
        sensitivity: bool = False,
    ) -> MedianCI:
        """``bootstrap_median_ci`` of the slopes (or the sensitivity slopes)."""
        values = self.sensitivity_slopes if sensitivity else self.slopes
        return bootstrap_median_ci(values, n_boot=n_boot, level=level, seed=seed)


def resolution_floor(
    ref_max_abs: np.ndarray | Sequence[float], compute_dtype: torch.dtype
) -> np.ndarray:
    """Half a ULP at ``ref_max_abs`` in ``compute_dtype``, relative to it.

    ``r = ulp(m, compute_dtype) / (2 * m)``. Entries that are not finite and
    positive give NaN.
    """
    m = np.asarray(ref_max_abs, dtype=np.float64)
    gap = ulp(torch.from_numpy(m.copy()), compute_dtype).numpy()
    valid = np.isfinite(m) & (m > 0)
    out = np.full(m.shape, np.nan)
    np.divide(gap, 2.0 * m, out=out, where=valid)
    return out


def _ols(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Intercept and slope of the least-squares line ``y = a + b * t``."""
    tc = t - t.mean()
    b = float(np.dot(tc, y - y.mean()) / np.dot(tc, tc))
    a = float(y.mean() - b * t.mean())
    return a, b


def _rows(values: object, name: str) -> list[np.ndarray]:
    """Split per-prompt input into a list of 1-D float64 arrays.

    Accepts a 2-D array ``[prompt, step]`` or a sequence of 1-D sequences
    (prompts may differ in length). A flat sequence of numbers is refused:
    it is one prompt, and the caller should wrap it in a list.
    """
    if isinstance(values, np.ndarray) and values.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D [prompt, step] or a sequence of per-prompt "
            f"sequences, got an array of shape {values.shape}"
        )
    if isinstance(values, (str, bytes)) or not isinstance(
        values, (Sequence, np.ndarray)
    ):
        raise TypeError(
            f"{name} must be a sequence of per-prompt sequences, "
            f"got {type(values).__name__}"
        )
    rows = []
    for i, row in enumerate(values):
        arr = np.asarray(row, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(
                f"{name}[{i}] must be a 1-D sequence of per-step values, "
                f"got shape {arr.shape}"
            )
        rows.append(arr)
    if not rows:
        raise ValueError(f"{name} has no prompts")
    return rows


def fit_prompt(
    d_rel: np.ndarray | Sequence[float],
    ref_max_abs: np.ndarray | Sequence[float],
    compute_dtype: torch.dtype,
) -> PromptFit | None:
    """Fit ``log d_rel(t) = a + b * t``, ``t = 1..T``, for one prompt.

    Values at or below the resolution floor are replaced by it. Returns
    ``None`` when any step is non-finite (the prompt is excluded).
    """
    d = np.asarray(d_rel, dtype=np.float64)
    m = np.asarray(ref_max_abs, dtype=np.float64)
    if d.ndim != 1 or m.ndim != 1:
        raise ValueError(
            f"d_rel and ref_max_abs must be 1-D, got {d.shape} and {m.shape}"
        )
    if d.shape != m.shape:
        raise ValueError(f"step count differs: d_rel {d.shape} vs ref {m.shape}")
    if d.size < 2:
        raise ValueError(f"a slope needs at least 2 steps, got {d.size}")
    if np.any(d < 0) or np.any(m < 0):
        raise ValueError("d_rel and ref_max_abs must be non-negative")

    r = resolution_floor(m, compute_dtype)
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(r))):
        return None
    at_floor = d <= r
    n_clamped = int(at_floor.sum())
    y = np.log(np.maximum(d, r))
    if n_clamped == d.size:
        return PromptFit(
            a=float(y.mean()),
            b=0.0,
            n_steps=d.size,
            n_clamped=n_clamped,
            identical=True,
        )
    t = np.arange(1, d.size + 1, dtype=np.float64)
    a, b = _ols(t, y)
    return PromptFit(a=a, b=b, n_steps=d.size, n_clamped=n_clamped, identical=False)


def _sensitivity_slope(
    d: np.ndarray, m: np.ndarray, compute_dtype: torch.dtype
) -> float | None:
    """Slope with the at-floor steps dropped, or None if too few remain."""
    r = resolution_floor(m, compute_dtype)
    keep = d > r
    if int(keep.sum()) < MIN_SENSITIVITY_STEPS:
        return None
    t = np.arange(1, d.size + 1, dtype=np.float64)[keep]
    _, b = _ols(t, np.log(d[keep]))
    return b


def growth_slopes(
    d_rel: np.ndarray | Sequence[Sequence[float]],
    ref_max_abs: np.ndarray | Sequence[Sequence[float]],
    compute_dtype: torch.dtype,
) -> GrowthSlopes:
    """Per-prompt growth slope of ``log d_rel(t)`` for every prompt.

    Args:
        d_rel: ``d_rel[i][t]`` for prompt ``i``, step ``t`` (0-based here,
            ``t + 1`` in the fit). A 2-D array or a sequence of sequences;
            prompts may have different lengths, each at least 2.
        ref_max_abs: Reference ``max|logit|`` with the same layout.
        compute_dtype: Dtype the device computed in; sets the resolution
            floor.
    """
    d_rows = _rows(d_rel, "d_rel")
    m_rows = _rows(ref_max_abs, "ref_max_abs")
    if len(d_rows) != len(m_rows):
        raise ValueError(
            f"prompt count differs: d_rel {len(d_rows)} vs ref_max_abs {len(m_rows)}"
        )

    slopes: list[float] = []
    intercepts: list[float] = []
    index: list[int] = []
    identical: list[bool] = []
    clamped: list[float] = []
    excluded: list[int] = []
    sens: list[float] = []
    sens_index: list[int] = []
    for i, (d, m) in enumerate(zip(d_rows, m_rows, strict=True)):
        if d.shape != m.shape:
            raise ValueError(
                f"prompt {i}: step count differs: d_rel {d.size} vs "
                f"ref_max_abs {m.size}"
            )
        try:
            fit = fit_prompt(d, m, compute_dtype)
        except ValueError as e:
            raise ValueError(f"prompt {i}: {e}") from None
        if fit is None:
            excluded.append(i)
            continue
        slopes.append(fit.b)
        intercepts.append(fit.a)
        index.append(i)
        identical.append(fit.identical)
        clamped.append(fit.n_clamped / fit.n_steps)
        s = _sensitivity_slope(d, m, compute_dtype)
        if s is not None:
            sens.append(s)
            sens_index.append(i)

    return GrowthSlopes(
        slopes=np.asarray(slopes, dtype=np.float64),
        intercepts=np.asarray(intercepts, dtype=np.float64),
        prompt_index=np.asarray(index, dtype=np.int64),
        identical=np.asarray(identical, dtype=bool),
        clamped_frac=np.asarray(clamped, dtype=np.float64),
        n_identical=int(sum(identical)),
        n_excluded=len(excluded),
        excluded=tuple(excluded),
        sensitivity_slopes=np.asarray(sens, dtype=np.float64),
        sensitivity_index=np.asarray(sens_index, dtype=np.int64),
        n_prompts=len(d_rows),
        compute_dtype=str(compute_dtype).replace("torch.", ""),
    )


def bootstrap_median_ci(
    values: np.ndarray | Sequence[float],
    n_boot: int = DEFAULT_N_BOOT,
    level: float = DEFAULT_LEVEL,
    seed: int = 0,
) -> MedianCI:
    """Median with a percentile bootstrap interval, resampling ``values``.

    Draws ``n_boot`` resamples of the values with replacement (one value per
    prompt), takes the median of each, and reports the ``(1 - level) / 2``
    and ``(1 + level) / 2`` quantiles of those medians. The same ``seed``
    gives the same output.

    Args:
        values: One finite value per independent unit (prompt).
        n_boot: Number of resamples.
        level: Coverage of the interval, in (0, 1).
        seed: Seed for ``numpy.random.default_rng``; recorded in the output.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1:
        raise ValueError(f"values must be 1-D, got shape {v.shape}")
    if v.size == 0:
        raise ValueError("values is empty")
    if not np.all(np.isfinite(v)):
        raise ValueError("values must all be finite")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)):
        raise TypeError(f"n_boot must be an int, got {type(n_boot).__name__}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be at least 1, got {n_boot}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")

    rng = np.random.default_rng(seed)
    n = v.size
    block = max(1, _BOOT_BLOCK_ELEMS // n)
    medians = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, block):
        stop = min(start + block, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        medians[start:stop] = np.median(v[idx], axis=1)
    low, high = np.quantile(medians, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return MedianCI(
        median=float(np.median(v)),
        low=float(low),
        high=float(high),
        n=int(n),
        n_boot=int(n_boot),
        seed=int(seed),
        level=float(level),
    )
