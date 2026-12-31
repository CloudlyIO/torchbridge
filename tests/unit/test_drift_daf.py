"""
Unit tests for the windowed and floor-relative amplification in
torchbridge.testing.drift_stats (issue #133).

  - The two tables in the issue, reproduced from the committed A10G traces
    (``max_diff`` used as d_rel, as in the issue; floor negligible).
  - Stationary trajectories give daf_w near 1 with a CI covering 1; an exact
    geometric trend gives its known late/early ratio.
  - A 100x smaller d_rel(1) moves daf_w only through the early-window median
    and multiplies the raw step-1 ratio by 100 (problem 1).
  - A trajectory exact at step 1 that diverges later gives daf_w > 1, not a
    frozen 1.0 (problem 3).
  - Floor-relative: identical inputs give exactly 1, prompts are paired by
    id, prompts present on one side only are refused.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from torchbridge.testing import drift_stats as ds

pytestmark = pytest.mark.unit

T = 50
REF_MAX = 20.0
RESULTS = Path(__file__).resolve().parents[2] / "results" / "paper1"
A10G = "qwen3-0.6b_cuda_a10g_vs_cpu_{}.json"


def _a10g(dtype: str) -> tuple[list[float], float]:
    data = json.loads((RESULTS / A10G.format(dtype)).read_text())
    return [s["max_diff"] for s in data["step_results"]], data["max_amplification"]


def _stationary(rng: np.random.Generator, n: int, steps: int = T) -> np.ndarray:
    a = math.log(1e-3) + rng.normal(0.0, 1.0, size=(n, 1))
    return np.exp(a + rng.normal(0.0, 0.3, size=(n, steps)))


def _ref(d: np.ndarray) -> np.ndarray:
    return np.full_like(d, REF_MAX)


# ── Tables from the issue, on the committed A10G traces ──────────────────────────


@pytest.mark.parametrize(
    "dtype,stored,k_lo,k_hi,rank",
    [
        ("bfloat16", 10.75, 6.14, 11.47, 10),
        ("float16", 5.75, 3.83, 6.24, 10),
        ("float32", 1.52, 1.39, 5.54, 44),
    ],
)
def test_issue_table_baseline_step(dtype, stored, k_lo, k_hi, rank):
    """Table 1: the step-1 ratio is one draw; other early baselines differ."""
    m, max_amp = _a10g(dtype)
    assert len(m) == 50
    # window = 1 makes base = d_1 and peak = max / d_1, the stored raw DAF.
    w1 = ds.windowed_daf([m], [[1.0] * 50], torch.float32, window=1)
    assert w1.peak[0] == pytest.approx(max_amp, rel=1e-12)
    assert round(w1.peak[0], 2) == pytest.approx(stored)
    ratios = [max(m) / m[k] for k in range(10)]
    assert round(min(ratios), 2) == pytest.approx(k_lo)
    assert round(max(ratios), 2) == pytest.approx(k_hi)
    assert sorted(m).index(m[0]) + 1 == rank


@pytest.mark.parametrize(
    "dtype,peak5,daf5,daf10",
    [
        ("bfloat16", 10.27, 0.96, 0.95),
        ("float16", 3.89, 0.75, 0.94),
        ("float32", 2.57, 0.71, 0.70),
    ],
)
def test_issue_table_windowed(dtype, peak5, daf5, daf10):
    """Table 2: peak / median(1-5), median(46-50) / median(1-5), w = 10."""
    m, _ = _a10g(dtype)
    ref = [[1.0] * 50]
    # The fp32 floor at |ref| = 1 is ~6e-8, far below every value: no clamping.
    assert min(m) > 1e-6
    w5 = ds.windowed_daf([m], ref, torch.float32, window=5)
    w10 = ds.windowed_daf([m], ref, torch.float32, window=10)
    assert round(w5.peak[0], 2) == pytest.approx(peak5)
    assert round(w5.daf[0], 2) == pytest.approx(daf5)
    assert round(w10.daf[0], 2) == pytest.approx(daf10)
    assert w5.base[0] == np.median(m[:5])
    assert w5.late[0] == np.median(m[-5:])


# ── Synthetic trajectories ───────────────────────────────────────────────────────


def test_stationary_daf_near_one_ci_covers_one():
    d = _stationary(np.random.default_rng(1), 200)
    res = ds.windowed_daf(d, _ref(d), torch.float32)
    ci = res.median_ci(n_boot=2000, seed=0)
    assert ci.low <= 1.0 <= ci.high
    assert ci.median == pytest.approx(1.0, abs=0.1)
    assert res.window == ds.DEFAULT_WINDOW == 5
    assert res.n_prompts == 200 and res.n_excluded == 0


@pytest.mark.parametrize("window", [1, 5, 10])
def test_geometric_trend_gives_known_ratio(window):
    g = 1.05
    t = np.arange(1, T + 1)
    d = np.vstack([c * g**t for c in (1e-4, 3e-4, 1e-3)])
    res = ds.windowed_daf(d, _ref(d), torch.float32, window=window)
    # The median of a monotone window is its middle step; the windows'
    # middles are T - window steps apart.
    np.testing.assert_allclose(res.daf, g ** (T - window), rtol=1e-12)
    np.testing.assert_allclose(res.peak, g**T / np.median(g ** t[:window]), rtol=1e-12)


def test_even_window_uses_mean_of_middle_pair():
    d = np.array([[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]]) * 1e-3
    res = ds.windowed_daf(d, _ref(d), torch.float32, window=4)
    assert res.base[0] == pytest.approx(2.5e-3)
    assert res.late[0] == pytest.approx(25e-3)
    assert res.daf[0] == pytest.approx(10.0)


def test_overlapping_windows_allowed():
    d = np.array([[1.0, 2.0, 4.0, 8.0, 16.0, 32.0]]) * 1e-3
    res = ds.windowed_daf(d, _ref(d), torch.float32, window=5)
    assert res.daf[0] == pytest.approx(2.0)  # median 4 -> median 8
    same = ds.windowed_daf(d[:, :5], _ref(d[:, :5]), torch.float32, window=5)
    assert same.daf[0] == 1.0


# ── Problem 1: one-sample denominator ────────────────────────────────────────────


def test_small_first_step_moves_only_early_median():
    rng = np.random.default_rng(7)
    d = _stationary(rng, 1)[0]
    d2 = d.copy()
    d2[0] = d[0] / 100.0
    ref = [np.full(T, REF_MAX)]
    old = ds.windowed_daf([d], ref, torch.float32)
    new = ds.windowed_daf([d2], ref, torch.float32)
    # The late window is untouched; the ratio moves exactly as the early median.
    assert new.late[0] == old.late[0]
    assert new.daf[0] / old.daf[0] == pytest.approx(old.base[0] / new.base[0])
    # The median of 5 ignores one outlier: it stays inside the original window.
    window = np.sort(d[:5])
    assert window[0] <= new.base[0] <= window[-1]
    assert new.base[0] >= np.sort(d2[:5])[1]
    # The raw step-1 ratio (window = 1 peak) is multiplied by 100.
    raw_old = ds.windowed_daf([d], ref, torch.float32, window=1).peak[0]
    raw_new = ds.windowed_daf([d2], ref, torch.float32, window=1).peak[0]
    if d[0] != d.max():
        assert raw_new / raw_old == pytest.approx(100.0)


# ── Problem 3: exact first step ──────────────────────────────────────────────────


def test_exact_start_then_divergence_is_not_frozen():
    d = np.zeros(T)
    d[29:] = 1e-2 * 1.1 ** np.arange(T - 29)
    res = ds.windowed_daf([d], [np.full(T, REF_MAX)], torch.bfloat16)
    r = ds.resolution_floor(np.array([REF_MAX]), torch.bfloat16)[0]
    assert res.base[0] == pytest.approx(r)  # raised to the floor, never 0
    assert res.daf[0] > 1.0
    assert math.isfinite(res.daf[0])
    assert res.daf[0] == pytest.approx(np.median(d[-5:]) / r)


def test_all_exact_gives_floor_ratio():
    d = np.zeros((1, T))
    m = np.full((1, T), REF_MAX)
    res = ds.windowed_daf(d, m, torch.bfloat16)
    assert res.daf[0] == 1.0 and res.peak[0] == 1.0


def test_values_below_floor_are_all_the_same():
    m = np.full((1, T), REF_MAX)
    r = ds.resolution_floor(m[0], torch.bfloat16)[0]
    tail = 1e-2 * np.ones(T - 5)
    zero = ds.windowed_daf([np.r_[np.zeros(5), tail]], m, torch.bfloat16)
    tiny = ds.windowed_daf([np.r_[np.full(5, r / 7), tail]], m, torch.bfloat16)
    assert zero.daf[0] == tiny.daf[0]
    assert zero.base[0] == r


# ── Exclusion and validation ─────────────────────────────────────────────────────


def test_non_finite_prompt_excluded_and_listed():
    d = _stationary(np.random.default_rng(3), 4)
    m = _ref(d)
    d[1, 10] = np.nan
    m[2, 3] = 0.0  # all-zero-ish reference: no floor
    res = ds.windowed_daf(d, m, torch.float32, prompt_ids=["a", "b", "c", "d"])
    assert res.prompt_ids == ("a", "d")
    assert res.excluded == ("b", "c")
    assert res.n_excluded == 2 and res.n_prompts == 4
    assert res.all_prompt_ids == ("a", "b", "c", "d")
    assert res.daf.shape == res.base.shape == res.peak.shape == (2,)


def test_ragged_prompts():
    d = [np.full(8, 1e-3), np.full(20, 1e-3)]
    m = [np.full(8, REF_MAX), np.full(20, REF_MAX)]
    res = ds.windowed_daf(d, m, torch.float32)
    assert res.n_steps.tolist() == [8, 20]
    np.testing.assert_allclose(res.daf, 1.0)


@pytest.mark.parametrize(
    "kwargs,exc",
    [
        ({"window": 0}, ValueError),
        ({"window": True}, TypeError),
        ({"window": 2.0}, TypeError),
        ({"window": 11}, ValueError),
        ({"prompt_ids": ["a"]}, ValueError),
        ({"prompt_ids": ["a", "a"]}, ValueError),
        ({"prompt_ids": "ab"}, TypeError),
    ],
)
def test_windowed_daf_rejects(kwargs, exc):
    d = np.full((2, 10), 1e-3)
    with pytest.raises(exc):
        ds.windowed_daf(d, _ref(d), torch.float32, **kwargs)


def test_windowed_daf_rejects_bad_data():
    d = np.full((2, 10), 1e-3)
    with pytest.raises(ValueError, match="non-negative"):
        ds.windowed_daf(-d, _ref(d), torch.float32)
    with pytest.raises(ValueError, match="prompt count"):
        ds.windowed_daf(d, _ref(d)[:1], torch.float32)
    with pytest.raises(ValueError, match="step count"):
        ds.windowed_daf(d, _ref(d)[:, :9], torch.float32)
    with pytest.raises(ValueError):
        ds.windowed_daf(d[0], _ref(d)[0], torch.float32)


# ── Floor-relative ratio ─────────────────────────────────────────────────────────


def _pair_and_floor(seed: int = 0, n: int = 60, trend: float = 1.0):
    rng = np.random.default_rng(seed)
    floor = _stationary(rng, n)
    pair = _stationary(rng, n) * trend ** np.arange(1, T + 1)
    return (
        ds.windowed_daf(pair, _ref(pair), torch.float32),
        ds.windowed_daf(floor, _ref(floor), torch.float32),
    )


def test_identical_inputs_give_exactly_one():
    pair, _ = _pair_and_floor()
    rel = ds.floor_relative_daf(pair, pair, n_boot=500)
    assert rel.ratio == 1.0 and rel.low == 1.0 and rel.high == 1.0
    assert np.all(rel.log_ratio == 0.0)
    assert rel.pair_ci == rel.floor_ci
    assert rel.n == pair.daf.size and rel.excluded == ()


def test_known_constant_ratio():
    rng = np.random.default_rng(5)
    floor_d = _stationary(rng, 30)
    # Doubling the late window of every prompt doubles its daf_w.
    pair_d = floor_d.copy()
    pair_d[:, -5:] *= 2.0
    pair = ds.windowed_daf(pair_d, _ref(pair_d), torch.float32)
    floor = ds.windowed_daf(floor_d, _ref(floor_d), torch.float32)
    rel = ds.floor_relative_daf(pair, floor, n_boot=500)
    np.testing.assert_allclose(rel.log_ratio, math.log(2.0), rtol=1e-12)
    assert rel.ratio == pytest.approx(2.0)
    assert rel.low == pytest.approx(2.0) and rel.high == pytest.approx(2.0)


def test_pairing_is_by_prompt_id_not_position():
    rng = np.random.default_rng(11)
    floor_d = _stationary(rng, 20)
    pair_d = _stationary(rng, 20)
    ids = [f"p{i}" for i in range(20)]
    pair = ds.windowed_daf(pair_d, _ref(pair_d), torch.float32, prompt_ids=ids)
    floor = ds.windowed_daf(floor_d, _ref(floor_d), torch.float32, prompt_ids=ids)
    floor_rev = ds.windowed_daf(
        floor_d[::-1], _ref(floor_d), torch.float32, prompt_ids=ids[::-1]
    )
    a = ds.floor_relative_daf(pair, floor, n_boot=500, seed=3)
    b = ds.floor_relative_daf(pair, floor_rev, n_boot=500, seed=3)
    assert (a.ratio, a.low, a.high) == (b.ratio, b.low, b.high)
    assert np.array_equal(a.log_ratio, b.log_ratio)
    np.testing.assert_allclose(a.log_ratio, np.log(pair.daf) - np.log(floor.daf))


def test_trend_beyond_floor_has_ci_above_one():
    pair, floor = _pair_and_floor(trend=1.03)
    rel = ds.floor_relative_daf(pair, floor, n_boot=2000)
    assert rel.low > 1.0
    assert rel.ratio == pytest.approx(1.03 ** (T - 5), rel=0.25)
    assert rel.pair_ci.median > rel.floor_ci.median


def test_stationary_pair_and_floor_ci_covers_one():
    pair, floor = _pair_and_floor(seed=2)
    rel = ds.floor_relative_daf(pair, floor, n_boot=2000)
    assert rel.low <= 1.0 <= rel.high


def test_floor_relative_is_deterministic_by_seed():
    pair, floor = _pair_and_floor(seed=4)
    a = ds.floor_relative_daf(pair, floor, n_boot=300, seed=9)
    b = ds.floor_relative_daf(pair, floor, n_boot=300, seed=9)
    assert (a.ratio, a.low, a.high) == (b.ratio, b.low, b.high)
    assert a.log_ratio_ci.seed == 9


def test_prompt_on_one_side_only_is_refused():
    d = _stationary(np.random.default_rng(6), 3)
    pair = ds.windowed_daf(d, _ref(d), torch.float32, prompt_ids=["a", "b", "c"])
    floor = ds.windowed_daf(d, _ref(d), torch.float32, prompt_ids=["a", "b", "x"])
    with pytest.raises(ValueError, match="only in pair: \\['c'\\]"):
        ds.floor_relative_daf(pair, floor, n_boot=100)
    short = ds.windowed_daf(d[:2], _ref(d[:2]), torch.float32, prompt_ids=["a", "b"])
    with pytest.raises(ValueError, match="same prompts"):
        ds.floor_relative_daf(pair, short, n_boot=100)


def test_prompt_excluded_on_one_side_is_listed():
    d = _stationary(np.random.default_rng(8), 4)
    bad = d.copy()
    bad[2, 0] = np.inf
    pair = ds.windowed_daf(d, _ref(d), torch.float32)
    floor = ds.windowed_daf(bad, _ref(bad), torch.float32)
    rel = ds.floor_relative_daf(pair, floor, n_boot=100)
    assert rel.prompt_ids == (0, 1, 3)
    assert rel.excluded == (2,)


def test_floor_relative_rejects_mismatched_settings():
    d = _stationary(np.random.default_rng(9), 3)
    w5 = ds.windowed_daf(d, _ref(d), torch.float32, window=5)
    w10 = ds.windowed_daf(d, _ref(d), torch.float32, window=10)
    bf = ds.windowed_daf(d, _ref(d), torch.bfloat16, window=5)
    with pytest.raises(ValueError, match="window"):
        ds.floor_relative_daf(w5, w10, n_boot=100)
    with pytest.raises(ValueError, match="compute_dtype"):
        ds.floor_relative_daf(w5, bf, n_boot=100)
    with pytest.raises(TypeError):
        ds.floor_relative_daf(w5, d, n_boot=100)  # type: ignore[arg-type]


def test_floor_relative_with_no_common_valid_prompt():
    d = np.full((1, T), np.nan)
    ok = np.full((1, T), 1e-3)
    a = ds.windowed_daf(d, _ref(ok), torch.float32)
    b = ds.windowed_daf(ok, _ref(ok), torch.float32)
    with pytest.raises(ValueError, match="no prompt"):
        ds.floor_relative_daf(a, b, n_boot=100)
