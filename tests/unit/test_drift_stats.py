"""
Unit tests for torchbridge.testing.drift_stats.

Follows the verification plan in issue #132:
  - Synthetic trajectories with a known slope recover it; the bootstrap CI
    covers the true median at about the nominal rate; under b = 0 with AR(1)
    step errors the rule "CI lower bound > 0" fires at about 2.5%.
  - Zero handling: any value below the resolution floor gives the same fit
    (no free epsilon); all-floor prompts are identical with b = 0; a
    non-finite step excludes the prompt.
  - The floor r_t checked against numpy.spacing, OLS against numpy.polyfit,
    bootstrap determinism by seed.
Simulation sizes are kept small (fixed seeds, reduced n_boot) so the file
runs in a few seconds.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from torchbridge.testing import drift_stats as ds

pytestmark = pytest.mark.unit

T = 50
REF_MAX = 20.0  # fp32 floor at |logit| 20 is ~4.8e-8; bf16 ~3.1e-3


def _trajectories(
    rng: np.random.Generator,
    n_prompts: int,
    b: float,
    noise: float = 0.3,
    phi: float = 0.0,
    steps: int = T,
) -> tuple[np.ndarray, np.ndarray]:
    """``log d = a_i + b * t + e_t`` with prompt intercepts around log 1e-3.

    ``e_t`` is AR(1) with coefficient ``phi`` and stationary s.d. ``noise``.
    Values stay far above the fp32 floor, so nothing is clamped.
    """
    t = np.arange(1, steps + 1)
    a = math.log(1e-3) + rng.normal(0.0, 1.0, size=(n_prompts, 1))
    innov = rng.normal(0.0, noise * math.sqrt(1.0 - phi**2), size=(n_prompts, steps))
    e = np.empty_like(innov)
    e[:, 0] = rng.normal(0.0, noise, size=n_prompts)
    for k in range(1, steps):
        e[:, k] = phi * e[:, k - 1] + innov[:, k]
    d = np.exp(a + b * t + e)
    return d, np.full_like(d, REF_MAX)


# ── Known slopes, coverage, false-positive rate ──────────────────────────────────


@pytest.mark.parametrize("b", [-0.05, 0.0, 0.02, 0.1])
def test_known_slope_is_recovered(b: float) -> None:
    rng = np.random.default_rng(1)
    d, m = _trajectories(rng, 100, b)
    fits = ds.growth_slopes(d, m, torch.float32)
    assert fits.slopes.shape == (100,)
    assert fits.n_excluded == 0
    assert fits.n_identical == 0
    assert np.all(fits.clamped_frac == 0.0)
    ci = fits.median_ci(n_boot=1000)
    assert ci.median == pytest.approx(b, abs=0.003)
    assert ci.low <= b <= ci.high


def test_bootstrap_ci_covers_true_median_at_nominal_rate() -> None:
    rng = np.random.default_rng(2)
    b = 0.02
    reps = 200
    covered = 0
    for _ in range(reps):
        d, m = _trajectories(rng, 30, b)
        ci = ds.growth_slopes(d, m, torch.float32).median_ci(n_boot=500)
        covered += ci.low <= b <= ci.high
    assert 0.88 <= covered / reps <= 0.99


def test_ar1_null_false_positive_rate_is_about_two_and_a_half_percent() -> None:
    rng = np.random.default_rng(3)
    reps = 300
    fired = 0
    for _ in range(reps):
        d, m = _trajectories(rng, 50, 0.0, phi=0.8)
        ci = ds.growth_slopes(d, m, torch.float32).median_ci(n_boot=500)
        fired += ci.low > 0
    # Nominal 2.5%; 9 of 300 with this seed. A pooled step-level test fires
    # far more often under the same correlated errors.
    assert 0.005 <= fired / reps <= 0.06


# ── Zeros, the resolution floor, exclusion ───────────────────────────────────────


def _zeros_then_signal(zero_value: float) -> list[float]:
    """Steps 1-10 at ``zero_value``, then a rising signal above the fp32 floor."""
    return [zero_value] * 10 + [1e-6 * math.exp(0.05 * k) for k in range(40)]


def test_zero_encoding_does_not_change_the_slope() -> None:
    m = np.full(T, REF_MAX)
    r = float(ds.resolution_floor(m[:1], torch.float32)[0])
    variants = [0.0, 1e-30, 1e-12, 0.5 * r, r]
    fits = [ds.fit_prompt(_zeros_then_signal(z), m, torch.float32) for z in variants]
    assert all(f is not None for f in fits)
    bs = {f.b for f in fits if f is not None}
    assert len(bs) == 1
    first = fits[0]
    assert first is not None
    assert first.n_clamped == 10
    assert first.identical is False
    assert first.b > 0


def test_all_zero_prompt_is_identical_with_slope_zero() -> None:
    d = [np.zeros(T), _zeros_then_signal(0.0)]
    m = np.full((2, T), REF_MAX)
    fits = ds.growth_slopes(d, m, torch.float32)
    assert fits.n_identical == 1
    assert fits.identical.tolist() == [True, False]
    assert fits.slopes[0] == 0.0
    assert fits.clamped_frac[0] == 1.0
    assert fits.clamped_frac[1] == pytest.approx(10 / T)
    # Identical prompts stay in the median.
    assert fits.slopes.shape == (2,)


def test_values_below_the_bf16_floor_are_identical() -> None:
    # 1e-6 is far below bf16's half ULP at 20 (~3.1e-3), so the prompt only
    # differs below the format's resolution.
    d = [_zeros_then_signal(0.0)]
    fits = ds.growth_slopes(d, [np.full(T, REF_MAX)], torch.bfloat16)
    assert fits.n_identical == 1
    assert fits.slopes.tolist() == [0.0]


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_step_excludes_the_prompt(bad: float) -> None:
    rng = np.random.default_rng(4)
    d, m = _trajectories(rng, 4, 0.02)
    d[2, 17] = bad
    fits = ds.growth_slopes(d, m, torch.float32)
    assert fits.n_excluded == 1
    assert fits.excluded == (2,)
    assert fits.prompt_index.tolist() == [0, 1, 3]
    assert fits.slopes.shape == (3,)
    assert 2 not in fits.sensitivity_index.tolist()


@pytest.mark.parametrize("bad_ref", [0.0, math.nan, math.inf])
def test_unusable_reference_magnitude_excludes_the_prompt(bad_ref: float) -> None:
    rng = np.random.default_rng(5)
    d, m = _trajectories(rng, 2, 0.0)
    m[0, 3] = bad_ref
    fits = ds.growth_slopes(d, m, torch.float32)
    assert fits.excluded == (0,)


@pytest.mark.parametrize(
    "torch_dtype, np_dtype", [(torch.float32, np.float32), (torch.float16, np.float16)]
)
def test_resolution_floor_matches_numpy_spacing(
    torch_dtype: torch.dtype, np_dtype: type
) -> None:
    rng = np.random.default_rng(6)
    m = np.concatenate([rng.uniform(0.01, 60000.0, 500), [1.0, 2.0, 20.0, 0.5]])
    expected = np.spacing(m.astype(np_dtype)).astype(np.float64) / (2.0 * m)
    np.testing.assert_array_equal(ds.resolution_floor(m, torch_dtype), expected)


def test_resolution_floor_known_values() -> None:
    # The examples in issue #132: max |logit| = 20.
    assert ds.resolution_floor([20.0], torch.bfloat16)[0] == pytest.approx(3.125e-3)
    assert ds.resolution_floor([20.0], torch.float32)[0] == pytest.approx(
        4.768e-8, rel=1e-3
    )


# ── Sensitivity variant ──────────────────────────────────────────────────────────


def test_sensitivity_drops_clamped_steps_and_keeps_original_t() -> None:
    m = np.full(T, REF_MAX)
    d = _zeros_then_signal(0.0)
    fits = ds.growth_slopes([d, np.zeros(T)], [m, m], torch.float32)
    # The signal is exactly log-linear with slope 0.05 after the clamped steps.
    assert fits.sensitivity_index.tolist() == [0]
    assert fits.sensitivity_slopes[0] == pytest.approx(0.05, rel=1e-9)
    # The primary fit includes the floor steps and so differs.
    assert fits.slopes[0] != pytest.approx(0.05)


def test_sensitivity_needs_ten_unclamped_steps() -> None:
    m = np.full(20, REF_MAX)
    nine = [0.0] * 11 + [1e-6] * 9
    ten = [0.0] * 10 + [1e-6 * (1 + k) for k in range(10)]
    fits = ds.growth_slopes([nine, ten], [m, m], torch.float32)
    assert fits.prompt_index.tolist() == [0, 1]
    assert fits.sensitivity_index.tolist() == [1]
    ci = fits.median_ci(n_boot=100, sensitivity=True)
    assert ci.n == 1


# ── OLS and bootstrap cross-checks ───────────────────────────────────────────────


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ols_matches_numpy_polyfit(seed: int) -> None:
    rng = np.random.default_rng(seed)
    d, m = _trajectories(rng, 1, 0.03, steps=37)
    fit = ds.fit_prompt(d[0], m[0], torch.float32)
    assert fit is not None
    b, a = np.polyfit(np.arange(1, 38), np.log(d[0]), 1)
    assert fit.b == pytest.approx(b, rel=1e-10, abs=1e-14)
    assert fit.a == pytest.approx(a, rel=1e-10)
    assert fit.n_steps == 37
    assert fit.n_clamped == 0


def test_bootstrap_same_seed_same_output_different_seed_different() -> None:
    v = np.random.default_rng(7).normal(size=40)
    a = ds.bootstrap_median_ci(v, n_boot=2000, seed=11)
    b = ds.bootstrap_median_ci(v, n_boot=2000, seed=11)
    others = [ds.bootstrap_median_ci(v, n_boot=2000, seed=s) for s in (12, 13, 14)]
    c = others[0]
    assert a == b
    # The bounds land on a few discrete order-statistic values, so two seeds
    # can agree by chance; across several seeds they must not all agree.
    assert any((a.low, a.high) != (o.low, o.high) for o in others)
    assert a.median == c.median == float(np.median(v))
    assert (a.n, a.n_boot, a.seed, a.level) == (40, 2000, 11, 0.95)


def test_bootstrap_block_size_does_not_change_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v = np.random.default_rng(8).normal(size=25)
    whole = ds.bootstrap_median_ci(v, n_boot=300, seed=3)
    monkeypatch.setattr(ds, "_BOOT_BLOCK_ELEMS", 25 * 7)
    blocked = ds.bootstrap_median_ci(v, n_boot=300, seed=3)
    assert whole == blocked


def test_bootstrap_interval_contains_median_and_narrows_with_level() -> None:
    v = np.random.default_rng(9).normal(size=60)
    wide = ds.bootstrap_median_ci(v, n_boot=2000, level=0.99)
    narrow = ds.bootstrap_median_ci(v, n_boot=2000, level=0.5)
    assert wide.low <= narrow.low <= narrow.median <= narrow.high <= wide.high


def test_bootstrap_constant_values() -> None:
    ci = ds.bootstrap_median_ci([0.0] * 5, n_boot=50)
    assert (ci.median, ci.low, ci.high) == (0.0, 0.0, 0.0)


# ── Input validation ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        ({"values": []}, ValueError),
        ({"values": [[1.0, 2.0]]}, ValueError),
        ({"values": [1.0, math.nan]}, ValueError),
        ({"values": [1.0], "n_boot": 0}, ValueError),
        ({"values": [1.0], "n_boot": 10.0}, TypeError),
        ({"values": [1.0], "level": 1.0}, ValueError),
        ({"values": [1.0], "level": 0.0}, ValueError),
        ({"values": [1.0], "seed": 1.5}, TypeError),
    ],
)
def test_bootstrap_bad_input_is_refused(kwargs: dict, exc: type) -> None:
    with pytest.raises(exc):
        ds.bootstrap_median_ci(**kwargs)


def test_flat_sequence_is_refused() -> None:
    with pytest.raises(ValueError, match=r"d_rel\[0\] must be a 1-D"):
        ds.growth_slopes([0.1, 0.2, 0.3], [20.0, 20.0, 20.0], torch.float32)


def test_one_dimensional_array_is_refused() -> None:
    with pytest.raises(ValueError, match="2-D"):
        ds.growth_slopes(np.ones(5), np.ones(5), torch.float32)


def test_prompt_count_mismatch_is_refused() -> None:
    with pytest.raises(ValueError, match="prompt count differs"):
        ds.growth_slopes(np.ones((2, 5)), np.ones((3, 5)), torch.float32)


def test_step_count_mismatch_is_refused() -> None:
    with pytest.raises(ValueError, match="prompt 1: step count differs"):
        ds.growth_slopes(
            [np.ones(5), np.ones(5)], [np.ones(5), np.ones(4)], torch.float32
        )


def test_too_few_steps_is_refused() -> None:
    with pytest.raises(ValueError, match="prompt 0: a slope needs at least 2"):
        ds.growth_slopes([[0.1]], [[20.0]], torch.float32)


def test_negative_values_are_refused() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        ds.growth_slopes([[0.1, -0.1]], [[20.0, 20.0]], torch.float32)


def test_no_prompts_is_refused() -> None:
    with pytest.raises(ValueError, match="no prompts"):
        ds.growth_slopes([], [], torch.float32)


def test_ragged_prompts_are_accepted() -> None:
    rng = np.random.default_rng(10)
    d1, m1 = _trajectories(rng, 1, 0.0, steps=20)
    d2, m2 = _trajectories(rng, 1, 0.0, steps=45)
    fits = ds.growth_slopes([d1[0], d2[0]], [m1[0], m2[0]], torch.float32)
    assert fits.n_prompts == 2
    assert fits.slopes.shape == (2,)
    assert fits.compute_dtype == "float32"
