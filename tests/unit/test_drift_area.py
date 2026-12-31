"""
Unit tests for the area statistic in torchbridge.testing.drift_stats.

Follows the verification plan in issue #134:
  - A constant series c gives area c, a ramp 0..c gives c / 2, all zeros 0.
  - Matches numpy.trapezoid(d) / (len(d) - 1) on random inputs.
  - Scaling d_rel scales the area; prompt order does not change the median
    or, for a fixed seed, the CI.
  - Non-finite steps and length-1 prompts are excluded and counted; a floor
    area of 0 is counted separately and never gives inf in the ratio.
  - The normalised areas measured on the committed A10G traces (issue table).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from torchbridge.testing import drift_stats as ds

pytestmark = pytest.mark.unit

_trapezoid = getattr(np, "trapezoid", None) or np.trapz

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "paper1"


# ── Hand checks ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("c", [0.0, 1e-7, 0.3125, 4.0])
@pytest.mark.parametrize("steps", [2, 3, 50])
def test_constant_series_gives_its_value(c: float, steps: int) -> None:
    assert ds.normalised_area([c] * steps) == pytest.approx(c, rel=1e-15, abs=0)


@pytest.mark.parametrize("steps", [2, 5, 50])
def test_linear_ramp_gives_half_its_top(steps: int) -> None:
    c = 0.8
    ramp = np.linspace(0.0, c, steps)
    assert ds.normalised_area(ramp) == pytest.approx(c / 2, rel=1e-14)


def test_all_zero_series_gives_zero() -> None:
    areas = ds.drift_area(np.zeros((3, 20)))
    assert areas.values.tolist() == [0.0, 0.0, 0.0]
    assert areas.n_excluded == 0


def test_end_points_are_half_weighted() -> None:
    # (1 + 2)/2 + (2 + 6)/2 = 5.5, over T - 1 = 2 intervals.
    assert ds.normalised_area([1.0, 2.0, 6.0]) == pytest.approx(2.75)
    # A spike at an end step moves the area half as much as an interior one.
    base = np.zeros(11)
    end, mid = base.copy(), base.copy()
    end[0] = 1.0
    mid[5] = 1.0
    assert ds.normalised_area(mid) == pytest.approx(2 * ds.normalised_area(end))


@pytest.mark.parametrize("seed", range(5))
def test_matches_numpy_trapezoid(seed: int) -> None:
    rng = np.random.default_rng(seed)
    steps = int(rng.integers(2, 200))
    d = rng.lognormal(math.log(1e-3), 2.0, size=steps)
    expected = _trapezoid(d) / (steps - 1)
    assert ds.normalised_area(d) == pytest.approx(expected, rel=1e-12)


def test_scaling_d_rel_scales_the_area() -> None:
    rng = np.random.default_rng(7)
    d = rng.lognormal(math.log(1e-4), 1.0, size=(6, 40))
    a1 = ds.drift_area(d).values
    a2 = ds.drift_area(2.0 * d).values
    np.testing.assert_allclose(a2, 2.0 * a1, rtol=1e-14)


def test_prompt_order_does_not_change_median_or_ci() -> None:
    rng = np.random.default_rng(8)
    d = rng.lognormal(math.log(1e-3), 1.0, size=(25, 30))
    perm = rng.permutation(25)
    a = ds.drift_area(d)
    b = ds.drift_area(d[perm])
    np.testing.assert_allclose(np.sort(a.values), np.sort(b.values))
    # Odd n_boot and a level off the round quantiles make the bounds
    # interpolate between distinct bootstrap medians, so any dependence on
    # input order would show.
    for level in (0.95, 0.9, 0.8):
        ci_a = a.median_ci(n_boot=101, level=level, seed=3)
        ci_b = b.median_ci(n_boot=101, level=level, seed=3)
        ci_c = ds.bootstrap_median_ci(a.values[::-1], n_boot=101, level=level, seed=3)
        assert ci_a == ci_b == ci_c


def test_median_ci_matches_bootstrap_median_ci() -> None:
    rng = np.random.default_rng(9)
    areas = ds.drift_area(rng.lognormal(0.0, 1.0, size=(15, 10)))
    assert areas.median_ci(n_boot=500, seed=1) == ds.bootstrap_median_ci(
        areas.values, n_boot=500, seed=1
    )


def test_one_spike_moves_the_area_only_modestly() -> None:
    # Issue framing: a single spike that sets max_amplification is a small
    # share of the integrated measure.
    d = np.full(50, 0.3)
    spiked = d.copy()
    spiked[13] = 3.0
    assert ds.normalised_area(spiked) / ds.normalised_area(d) < 1.2


# ── Exclusions ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_step_excludes_and_counts_the_prompt(bad: float) -> None:
    d = np.full((4, 10), 1e-3)
    d[2, 4] = bad
    areas = ds.drift_area(d)
    assert areas.prompt_index.tolist() == [0, 1, 3]
    assert areas.non_finite == (2,)
    assert areas.too_short == ()
    assert areas.n_excluded == 1
    assert areas.excluded == (2,)
    assert np.all(np.isfinite(areas.values))


def test_short_prompts_are_excluded_and_counted() -> None:
    d = [[1e-3, 2e-3, 3e-3], [5e-3], [], [math.nan], [1e-3, 1e-3]]
    areas = ds.drift_area(d)
    assert areas.prompt_index.tolist() == [0, 4]
    # A length-1 NaN prompt counts as too short, not non-finite.
    assert areas.too_short == (1, 2, 3)
    assert areas.non_finite == ()
    assert areas.n_excluded == 3
    assert areas.n_prompts == 5


def test_ragged_prompts_use_their_own_length() -> None:
    d = [[0.0, 1.0], [0.0, 1.0, 2.0, 3.0], [2.0] * 7]
    areas = ds.drift_area(d)
    assert areas.values.tolist() == pytest.approx([0.5, 1.5, 2.0])
    assert areas.n_steps.tolist() == [2, 4, 7]
    assert areas.horizon is None


def test_fixed_horizon_truncates_and_excludes_shorter_prompts() -> None:
    d = [list(range(10)), list(range(4)), [0.0, 1.0, 2.0, math.nan, 9.0]]
    areas = ds.drift_area(d, horizon=3)
    # range(10)[:3] = 0,1,2 -> 1.0; range(4)[:3] -> 1.0; NaN after H is ignored.
    assert areas.values.tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert areas.n_steps.tolist() == [3, 3, 3]
    assert areas.horizon == 3
    longer = ds.drift_area(d, horizon=5)
    assert longer.prompt_index.tolist() == [0]
    assert longer.too_short == (1,)
    assert longer.non_finite == (2,)
    assert longer.excluded == (1, 2)


@pytest.mark.parametrize(
    "horizon, exc",
    [(1, ValueError), (0, ValueError), (True, TypeError), (2.0, TypeError)],
)
def test_bad_horizon_is_refused(horizon: object, exc: type) -> None:
    with pytest.raises(exc):
        ds.drift_area([[1.0, 2.0, 3.0]], horizon=horizon)  # type: ignore[arg-type]


def test_negative_values_are_refused() -> None:
    with pytest.raises(ValueError, match="prompt 1"):
        ds.drift_area([[1.0, 2.0], [1.0, -1e-9]])


def test_bad_layouts_are_refused() -> None:
    with pytest.raises(ValueError):
        ds.drift_area(np.ones(5))
    with pytest.raises(ValueError, match="1-D sequence"):
        ds.drift_area([1.0, 2.0])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        ds.drift_area([])
    with pytest.raises(ValueError):
        ds.normalised_area(np.ones((2, 2)))


# ── Paired ratio to a floor run ──────────────────────────────────────────────────


def test_ratio_of_constant_scaling_is_exact() -> None:
    rng = np.random.default_rng(10)
    floor = rng.lognormal(math.log(1e-6), 1.0, size=(12, 20))
    r = ds.drift_area_ratio(
        ds.drift_area(8.0 * floor), ds.drift_area(floor), n_boot=500, seed=0
    )
    assert r.ratio == pytest.approx(8.0, rel=1e-12)
    assert r.low == pytest.approx(8.0, rel=1e-12)
    assert r.high == pytest.approx(8.0, rel=1e-12)
    assert r.n == 12
    assert (r.n_floor_zero, r.n_pair_zero, r.n_unpaired) == (0, 0, 0)


def test_ratio_is_median_of_log_ratios_exponentiated() -> None:
    pair = ds.drift_area([[1.0, 1.0], [6.0, 6.0], [4.0, 4.0], [10.0, 10.0]])
    floor = ds.drift_area([[1.0, 1.0], [2.0, 2.0], [1.0, 1.0], [1.0, 1.0]])
    r = ds.drift_area_ratio(pair, floor, n_boot=200, seed=0)
    # Ratios 1, 3, 4, 10: median of logs is (log 3 + log 4) / 2.
    assert r.ratio == pytest.approx(math.sqrt(12.0))
    np.testing.assert_allclose(r.log_ratios, np.log([1.0, 3.0, 4.0, 10.0]))
    ci = ds.bootstrap_median_ci(r.log_ratios, n_boot=200, seed=0)
    assert r.low == pytest.approx(math.exp(ci.low))
    assert r.high == pytest.approx(math.exp(ci.high))
    assert r.low <= r.ratio <= r.high


def test_zero_floor_area_is_counted_not_infinite() -> None:
    pair = ds.drift_area([[1e-3, 1e-3], [2e-3, 2e-3], [0.0, 0.0], [3e-3, 3e-3]])
    floor = ds.drift_area([[1e-4, 1e-4], [0.0, 0.0], [0.0, 0.0], [1e-4, 1e-4]])
    r = ds.drift_area_ratio(pair, floor, n_boot=200, seed=0)
    assert r.floor_zero == (1, 2)  # both-zero counts as floor zero
    assert r.n_floor_zero == 2
    assert r.prompt_index.tolist() == [0, 3]
    assert np.all(np.isfinite(r.log_ratios))
    assert math.isfinite(r.ratio) and math.isfinite(r.high)


def test_zero_pair_area_is_counted_separately() -> None:
    pair = ds.drift_area([[0.0, 0.0], [2e-3, 2e-3]])
    floor = ds.drift_area([[1e-4, 1e-4], [1e-4, 1e-4]])
    r = ds.drift_area_ratio(pair, floor, n_boot=100, seed=0)
    assert r.pair_zero == (0,)
    assert r.prompt_index.tolist() == [1]
    assert r.ratio == pytest.approx(20.0)


def test_excluded_on_either_side_is_unpaired() -> None:
    pair = ds.drift_area([[1.0, 1.0], [math.nan, 1.0], [2.0, 2.0], [1.0, 1.0]])
    floor = ds.drift_area([[1.0, 1.0], [1.0, 1.0], [1.0], [0.5, 0.5]])
    r = ds.drift_area_ratio(pair, floor, n_boot=100, seed=0)
    assert r.unpaired == (1, 2)
    assert r.prompt_index.tolist() == [0, 3]


def test_ratio_refuses_mismatched_runs() -> None:
    a = ds.drift_area([[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="prompt count"):
        ds.drift_area_ratio(a, ds.drift_area([[1.0, 1.0]]))
    with pytest.raises(ValueError, match="horizon"):
        ds.drift_area_ratio(a, ds.drift_area([[1.0, 1.0], [1.0, 1.0]], horizon=2))


def test_ratio_with_no_defined_prompt_is_refused() -> None:
    a = ds.drift_area([[1.0, 1.0]])
    z = ds.drift_area([[0.0, 0.0]])
    with pytest.raises(ValueError, match="no prompt"):
        ds.drift_area_ratio(a, z)


def test_ratio_same_seed_same_output() -> None:
    rng = np.random.default_rng(11)
    p = ds.drift_area(rng.lognormal(0.0, 1.0, size=(20, 10)))
    f = ds.drift_area(rng.lognormal(0.0, 1.0, size=(20, 10)))
    r1 = ds.drift_area_ratio(p, f, n_boot=300, seed=5)
    r2 = ds.drift_area_ratio(p, f, n_boot=300, seed=5)
    assert (r1.ratio, r1.low, r1.high) == (r2.ratio, r2.low, r2.high)
    assert r1.seed == 5 and r1.n_boot == 300 and r1.level == 0.95


# ── Committed A10G traces (values from the issue's table) ────────────────────────


@pytest.mark.parametrize(
    "dtype, area, median_step",
    [
        ("bfloat16", 0.397, 0.3125),
        ("float16", 0.0453, 0.0391),
        ("float32", 4.32e-5, 3.90e-5),
    ],
)
def test_committed_a10g_traces_match_the_issue_table(
    dtype: str, area: float, median_step: float
) -> None:
    path = RESULTS_DIR / f"qwen3-0.6b_cuda_a10g_vs_cpu_{dtype}.json"
    if not path.is_file():
        pytest.skip(f"{path.name} is not present")
    steps = json.loads(path.read_text())["step_results"]
    d = [s["max_diff"] for s in steps]
    areas = ds.drift_area([d])
    assert areas.n_steps.tolist() == [50]
    assert areas.values[0] == pytest.approx(area, rel=5e-3)
    assert float(np.median(d)) == pytest.approx(median_step, rel=5e-3)
