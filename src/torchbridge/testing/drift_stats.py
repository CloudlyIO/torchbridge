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

Windowed amplification (secondary to the slope). The raw ratio
``d_t / d_1`` has a one-sample denominator, a max-over-steps numerator that
grows with the number of steps, and freezes at 1.0 when step 1 is exact.
``windowed_daf`` replaces it, per prompt, with medians over windows of ``w``
steps (default ``DEFAULT_WINDOW = 5``), after raising every step to its
resolution floor ``r_t``::

    base  = median(d_rel(1..w))
    daf_w = median(d_rel(T-w+1..T)) / base
    peak  = max_t d_rel(t) / base        (descriptive only)

``floor_relative_daf`` compares a device pair with a within-SKU floor (two
units of the same SKU) run on the same prompts, paired by prompt id::

    log_ratio_i = log daf_w(pair, i) - log daf_w(floor, i)
    ratio       = exp(median_i log_ratio_i)

with a bootstrap interval over prompts. An interval above 1 means the pair's
late/early drift exceeds what two copies of the same device show.

The slope is only meaningful when both sides of every comparison received
the same input tokens at every step (teacher-forced, or a shared token
stream).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from torchbridge.testing.drift_metrics import ulp

DEFAULT_N_BOOT = 10_000
DEFAULT_LEVEL = 0.95
MIN_SENSITIVITY_STEPS = 10
DEFAULT_WINDOW = 5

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


# ── Windowed and floor-relative amplification ─────────────────────────────────


@dataclass(frozen=True)
class WindowedDAF:
    """Per-prompt windowed amplification ``daf_w`` for a set of prompts.

    Arrays in the first group are aligned with each other and with
    ``prompt_ids``, one entry per prompt that was not excluded, in input
    order. All values use ``d_rel`` raised to the resolution floor ``r_t``.

    Attributes:
        daf: ``median(d_rel(T-w+1..T)) / base`` per kept prompt.
        base: ``median(d_rel(1..w))`` per kept prompt; never 0.
        late: ``median(d_rel(T-w+1..T))`` per kept prompt.
        peak: ``max_t d_rel(t) / base`` per kept prompt. Descriptive only:
            a maximum over steps grows with the number of steps even when
            nothing grows, so it is not a summary statistic.
        n_steps: ``T`` per kept prompt.
        prompt_ids: Id of each kept prompt.
        excluded: Ids of prompts dropped for a non-finite step.
        all_prompt_ids: Ids of every prompt given, kept or not, in order.
        window: ``w``.
        compute_dtype: Dtype that set the resolution floor, e.g. "bfloat16".
    """

    daf: np.ndarray
    base: np.ndarray
    late: np.ndarray
    peak: np.ndarray
    n_steps: np.ndarray
    prompt_ids: tuple[object, ...]
    excluded: tuple[object, ...]
    all_prompt_ids: tuple[object, ...]
    window: int
    compute_dtype: str

    @property
    def n_excluded(self) -> int:
        return len(self.excluded)

    @property
    def n_prompts(self) -> int:
        return len(self.all_prompt_ids)

    def median_ci(
        self,
        n_boot: int = DEFAULT_N_BOOT,
        level: float = DEFAULT_LEVEL,
        seed: int = 0,
    ) -> MedianCI:
        """``bootstrap_median_ci`` of the per-prompt ``daf``."""
        return bootstrap_median_ci(self.daf, n_boot=n_boot, level=level, seed=seed)


@dataclass(frozen=True)
class FloorRelativeDAF:
    """Pair ``daf_w`` relative to the within-SKU floor, paired by prompt.

    Attributes:
        ratio: ``exp(median_i log_ratio_i)``.
        low: Lower bound of the bootstrap interval for ``ratio``.
        high: Upper bound of the bootstrap interval for ``ratio``.
        log_ratio: ``log daf_w(pair, i) - log daf_w(floor, i)`` per paired
            prompt, aligned with ``prompt_ids``.
        log_ratio_ci: ``bootstrap_median_ci`` of ``log_ratio``; ``ratio``,
            ``low`` and ``high`` are its ``exp``.
        pair_ci: ``bootstrap_median_ci`` of the pair's ``daf`` over the
            paired prompts.
        floor_ci: The same for the floor's ``daf``.
        prompt_ids: Ids of the paired prompts.
        excluded: Ids given to both sides but dropped because one side
            excluded them for a non-finite step.
        window: ``w`` shared by both sides.
    """

    ratio: float
    low: float
    high: float
    log_ratio: np.ndarray
    log_ratio_ci: MedianCI
    pair_ci: MedianCI
    floor_ci: MedianCI
    prompt_ids: tuple[object, ...]
    excluded: tuple[object, ...]
    window: int

    @property
    def n(self) -> int:
        return len(self.prompt_ids)


def _check_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise TypeError(f"window must be an int, got {type(window).__name__}")
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}")


def windowed_daf(
    d_rel: np.ndarray | Sequence[Sequence[float]],
    ref_max_abs: np.ndarray | Sequence[Sequence[float]],
    compute_dtype: torch.dtype,
    window: int = DEFAULT_WINDOW,
    prompt_ids: Sequence[object] | None = None,
) -> WindowedDAF:
    """Late-window over early-window median of ``d_rel``, per prompt.

    Every step is first raised to its resolution floor
    ``r_t = ulp(ref_max_abs_t, compute_dtype) / (2 * ref_max_abs_t)``, so the
    baseline is never 0 and an exact first step does not freeze the ratio.
    Then ``base = median(d(1..w))``, ``daf = median(d(T-w+1..T)) / base`` and
    ``peak = max_t d(t) / base``. When ``T < 2w`` the two windows overlap.

    A prompt with any non-finite step (``d_rel`` NaN or inf, or a
    ``ref_max_abs`` that is not a finite positive number) is excluded and
    listed by id, never imputed.

    Args:
        d_rel: ``d_rel[i][t]`` for prompt ``i``, step ``t``. A 2-D array or a
            sequence of sequences; prompts may differ in length, each at
            least ``window`` steps.
        ref_max_abs: Reference ``max|logit|`` with the same layout.
        compute_dtype: Dtype the device computed in; sets the floor.
        window: ``w``, the number of steps in each window.
        prompt_ids: One unique id per prompt, used by
            ``floor_relative_daf`` to pair prompts. Defaults to the input
            index ``0..n-1``.
    """
    _check_window(window)
    d_rows = _rows(d_rel, "d_rel")
    m_rows = _rows(ref_max_abs, "ref_max_abs")
    if len(d_rows) != len(m_rows):
        raise ValueError(
            f"prompt count differs: d_rel {len(d_rows)} vs ref_max_abs {len(m_rows)}"
        )
    if prompt_ids is None:
        ids: tuple[object, ...] = tuple(range(len(d_rows)))
    else:
        if isinstance(prompt_ids, (str, bytes)):
            raise TypeError("prompt_ids must be a sequence of ids, not a string")
        ids = tuple(prompt_ids)
        if len(ids) != len(d_rows):
            raise ValueError(f"prompt_ids has {len(ids)} ids for {len(d_rows)} prompts")
        if len(set(ids)) != len(ids):
            raise ValueError("prompt_ids must be unique")

    daf: list[float] = []
    base: list[float] = []
    late: list[float] = []
    peak: list[float] = []
    n_steps: list[int] = []
    kept: list[object] = []
    excluded: list[object] = []
    for i, (d, m) in enumerate(zip(d_rows, m_rows, strict=True)):
        if d.shape != m.shape:
            raise ValueError(
                f"prompt {ids[i]!r}: step count differs: d_rel {d.size} vs "
                f"ref_max_abs {m.size}"
            )
        if d.size < window:
            raise ValueError(
                f"prompt {ids[i]!r}: {d.size} steps is fewer than window {window}"
            )
        if np.any(d < 0) or np.any(m < 0):
            raise ValueError(
                f"prompt {ids[i]!r}: d_rel and ref_max_abs must be non-negative"
            )
        r = resolution_floor(m, compute_dtype)
        if not (np.all(np.isfinite(d)) and np.all(np.isfinite(r))):
            excluded.append(ids[i])
            continue
        v = np.maximum(d, r)
        b = float(np.median(v[:window]))
        lt = float(np.median(v[-window:]))
        daf.append(lt / b)
        base.append(b)
        late.append(lt)
        peak.append(float(v.max()) / b)
        n_steps.append(int(d.size))
        kept.append(ids[i])

    return WindowedDAF(
        daf=np.asarray(daf, dtype=np.float64),
        base=np.asarray(base, dtype=np.float64),
        late=np.asarray(late, dtype=np.float64),
        peak=np.asarray(peak, dtype=np.float64),
        n_steps=np.asarray(n_steps, dtype=np.int64),
        prompt_ids=tuple(kept),
        excluded=tuple(excluded),
        all_prompt_ids=ids,
        window=int(window),
        compute_dtype=str(compute_dtype).replace("torch.", ""),
    )


def floor_relative_daf(
    pair: WindowedDAF,
    floor: WindowedDAF,
    n_boot: int = DEFAULT_N_BOOT,
    level: float = DEFAULT_LEVEL,
    seed: int = 0,
) -> FloorRelativeDAF:
    """``exp(median_i (log daf_w(pair, i) - log daf_w(floor, i)))`` with a CI.

    ``floor`` is the same prompts run on two units of the same SKU, same
    software and settings. Prompts are paired by id. The two inputs must
    have been given the same set of prompt ids and the same window; a prompt
    present in only one is refused, not dropped. A prompt excluded on either
    side for a non-finite step is left out of the pairing and listed in
    ``excluded``.

    The interval is the percentile bootstrap of the median log ratio over
    prompts (``bootstrap_median_ci``), mapped through ``exp``. ``pair_ci``
    and ``floor_ci`` are the medians of each side's ``daf`` over the same
    paired prompts, bootstrapped with the same seed.
    """
    if not isinstance(pair, WindowedDAF) or not isinstance(floor, WindowedDAF):
        raise TypeError("pair and floor must both be WindowedDAF results")
    if pair.window != floor.window:
        raise ValueError(f"window differs: pair {pair.window} vs floor {floor.window}")
    if pair.compute_dtype != floor.compute_dtype:
        raise ValueError(
            f"compute_dtype differs: pair {pair.compute_dtype} vs "
            f"floor {floor.compute_dtype}"
        )
    pair_all = set(pair.all_prompt_ids)
    floor_all = set(floor.all_prompt_ids)
    if pair_all != floor_all:
        only_pair = [p for p in pair.all_prompt_ids if p not in floor_all]
        only_floor = [p for p in floor.all_prompt_ids if p not in pair_all]
        raise ValueError(
            "pair and floor must cover the same prompts; "
            f"only in pair: {only_pair!r}, only in floor: {only_floor!r}"
        )

    pair_at = {p: k for k, p in enumerate(pair.prompt_ids)}
    floor_at = {p: k for k, p in enumerate(floor.prompt_ids)}
    ids: list[object] = []
    excluded: list[object] = []
    for p in pair.all_prompt_ids:
        if p in pair_at and p in floor_at:
            ids.append(p)
        else:
            excluded.append(p)
    if not ids:
        raise ValueError("no prompt is valid on both sides")

    pair_daf = pair.daf[[pair_at[p] for p in ids]]
    floor_daf = floor.daf[[floor_at[p] for p in ids]]
    log_ratio = np.log(pair_daf) - np.log(floor_daf)
    ci = bootstrap_median_ci(log_ratio, n_boot=n_boot, level=level, seed=seed)
    return FloorRelativeDAF(
        ratio=math.exp(ci.median),
        low=math.exp(ci.low),
        high=math.exp(ci.high),
        log_ratio=log_ratio,
        log_ratio_ci=ci,
        pair_ci=bootstrap_median_ci(pair_daf, n_boot=n_boot, level=level, seed=seed),
        floor_ci=bootstrap_median_ci(floor_daf, n_boot=n_boot, level=level, seed=seed),
        prompt_ids=tuple(ids),
        excluded=tuple(excluded),
        window=pair.window,
    )
