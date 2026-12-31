"""
Unit tests for torchbridge.testing.survival.

Covers the verification plan of the mismatch survival issue:
  - no censoring before T_max: S(t) equals the fraction with time > t
  - hand-worked example with ties and early censoring (6 prompts)
  - censoring tied with an event: the censored prompt is still at risk
  - all censored at T_max: S = 1, band [1, 1], median None
  - all mismatching at step 1: S = 0
  - Greenwood standard error against the textbook formula
  - bootstrap band reproducible for a fixed seed, width ~ 1/sqrt(n)
  - survival_record EOS rules
  - input validation
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from torchbridge.testing.survival import (
    SurvivalCurve,
    mismatch_survival,
    mismatch_survival_by_pair,
    survival_record,
)

# 6 prompts: mismatch at 2, 2, 5; censored at 3, 5, 8.
HAND_TIMES = [2, 2, 5, 3, 5, 8]
HAND_EVENTS = [True, True, True, False, False, False]


def _km_reference(times, events, t_max):
    """Exact Kaplan-Meier with Fractions, written independently of the module."""
    s = Fraction(1)
    out = []
    for t in range(1, t_max + 1):
        n = sum(1 for x in times if x >= t)
        d = sum(1 for x, e in zip(times, events, strict=True) if e and x == t)
        if n > 0:
            s *= 1 - Fraction(d, n)
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# Kaplan-Meier point estimate
# ---------------------------------------------------------------------------


class TestHandExample:
    def setup_method(self):
        self.c = mismatch_survival(HAND_TIMES, HAND_EVENTS, t_max=8, n_boot=200)

    def test_s_matches_hand_values(self):
        # t=1: 1; t=2: n=6, d=2 -> 2/3; t=3,4: 2/3 (censoring at 3 does not
        # move S); t=5: n=3, d=1 -> 2/3 * 2/3 = 4/9; t=6..8: 4/9.
        expected = [1, 2 / 3, 2 / 3, 2 / 3, 4 / 9, 4 / 9, 4 / 9, 4 / 9]
        np.testing.assert_allclose(self.c.s, expected, rtol=0, atol=1e-15)

    def test_risk_sets_and_counts(self):
        assert self.c.n_at_risk.tolist() == [6, 6, 4, 3, 3, 1, 1, 1]
        assert self.c.n_events.tolist() == [0, 2, 0, 0, 1, 0, 0, 0]
        assert self.c.n_censored.tolist() == [0, 0, 1, 0, 1, 0, 0, 1]

    def test_censored_tied_with_event_is_at_risk(self):
        # At step 5 one prompt mismatches and one is censored; both count in
        # n_5 = 3, so the factor is 1 - 1/3, not 1 - 1/2.
        assert self.c.n_at_risk[4] == 3
        assert self.c.s[4] == pytest.approx(4 / 9, abs=1e-15)

    def test_matches_fraction_reference(self):
        ref = _km_reference(HAND_TIMES, HAND_EVENTS, 8)
        np.testing.assert_allclose(self.c.s, [float(x) for x in ref], atol=1e-15)

    def test_median(self):
        # First step with S <= 0.5 is 5 (S = 4/9).
        assert self.c.median_time == 5

    def test_greenwood_textbook(self):
        # Var S(t) = S^2 * sum d/(n(n-d)).
        # t=2: (2/3)^2 * 2/(6*4) = 1/27.
        # t=5: (4/9)^2 * (2/24 + 1/(3*2)) = 16/81 * 1/4 = 4/81.
        se = self.c.greenwood_se
        assert se[0] == 0.0
        assert se[1] == pytest.approx(math.sqrt(1 / 27), rel=1e-12)
        assert se[2] == pytest.approx(math.sqrt(1 / 27), rel=1e-12)
        assert se[4] == pytest.approx(2 / 9, rel=1e-12)
        assert se[7] == pytest.approx(2 / 9, rel=1e-12)

    def test_grid_and_metadata(self):
        assert self.c.t.tolist() == list(range(1, 9))
        assert self.c.n_prompts == 6
        assert self.c.t_max == 8
        assert self.c.n_boot == 200
        assert self.c.seed == 0
        assert self.c.level == 0.95

    def test_band_contains_estimate(self):
        assert np.all(self.c.low <= self.c.s + 1e-12)
        assert np.all(self.c.s <= self.c.high + 1e-12)
        assert np.all((self.c.low >= 0) & (self.c.high <= 1))


class TestNoEarlyCensoring:
    def test_equals_empirical_fraction(self):
        rng = np.random.default_rng(3)
        t_max = 40
        n = 97
        times = rng.integers(1, t_max + 1, size=n)
        events = rng.random(n) < 0.7
        # Prompts without a mismatch are censored only at T_max.
        times = np.where(events, times, t_max)
        c = mismatch_survival(times, events, t_max=t_max, n_boot=50)
        frac = np.array([(times > t).mean() for t in range(1, t_max + 1)])
        # Censored prompts at t_max count as "time > t" for every t < t_max;
        # at t_max itself they are still unmismatched.
        frac[-1] = (~events | (times > t_max)).mean()
        np.testing.assert_allclose(c.s, frac, rtol=0, atol=1e-12)
        ref = _km_reference(times.tolist(), events.tolist(), t_max)
        np.testing.assert_allclose(c.s, [float(x) for x in ref], atol=1e-12)


class TestEdgeCases:
    def test_all_censored_at_t_max(self):
        c = mismatch_survival([10] * 7, [False] * 7, t_max=10, n_boot=300)
        assert np.all(c.s == 1.0)
        assert np.all(c.low == 1.0)
        assert np.all(c.high == 1.0)
        assert c.median_time is None
        assert c.median_low is None
        assert c.median_high is None
        assert np.all(c.greenwood_se == 0.0)

    def test_all_mismatch_at_step_one(self):
        c = mismatch_survival([1] * 5, [True] * 5, t_max=6, n_boot=100)
        assert np.all(c.s == 0.0)
        assert np.all(c.low == 0.0)
        assert np.all(c.high == 0.0)
        assert c.median_time == 1
        assert c.median_low == 1.0
        assert c.median_high == 1.0
        # Greenwood divides by n - d = 0 once S hits 0.
        assert np.all(np.isnan(c.greenwood_se))

    def test_risk_set_empties_before_t_max(self):
        # Last prompt censored at 3; steps 4..5 have nobody at risk and
        # leave S unchanged.
        c = mismatch_survival([2, 3], [True, False], t_max=5, n_boot=50)
        np.testing.assert_allclose(c.s, [1, 0.5, 0.5, 0.5, 0.5])
        assert c.n_at_risk.tolist() == [2, 2, 1, 0, 0]
        assert c.median_time == 2

    def test_single_prompt(self):
        c = mismatch_survival([4], [True], t_max=4, n_boot=20)
        np.testing.assert_allclose(c.s, [1, 1, 1, 0])
        np.testing.assert_allclose(c.low, c.s)
        np.testing.assert_allclose(c.high, c.s)

    def test_median_never_reached_is_none(self):
        c = mismatch_survival([3, 6, 6, 6], [True, False, False, False], t_max=6)
        assert c.s.min() == pytest.approx(0.75)
        assert c.median_time is None

    def test_numpy_inputs(self):
        c1 = mismatch_survival(HAND_TIMES, HAND_EVENTS, t_max=8, n_boot=100)
        c2 = mismatch_survival(
            np.array(HAND_TIMES, dtype=np.int32),
            np.array(HAND_EVENTS),
            t_max=np.int64(8),
            n_boot=100,
        )
        np.testing.assert_array_equal(c1.s, c2.s)
        np.testing.assert_array_equal(c1.low, c2.low)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


class TestBootstrap:
    def test_reproducible_for_fixed_seed(self):
        a = mismatch_survival(HAND_TIMES, HAND_EVENTS, t_max=8, n_boot=500, seed=7)
        b = mismatch_survival(HAND_TIMES, HAND_EVENTS, t_max=8, n_boot=500, seed=7)
        np.testing.assert_array_equal(a.low, b.low)
        np.testing.assert_array_equal(a.high, b.high)
        assert (a.median_low, a.median_high) == (b.median_low, b.median_high)

    def test_seed_changes_band(self):
        rng = np.random.default_rng(0)
        times = rng.integers(1, 30, size=40)
        events = rng.random(40) < 0.6
        a = mismatch_survival(times, events, t_max=30, n_boot=200, seed=1)
        b = mismatch_survival(times, events, t_max=30, n_boot=200, seed=2)
        assert not np.array_equal(a.low, b.low)
        np.testing.assert_array_equal(a.s, b.s)

    def test_block_split_gives_same_result(self, monkeypatch):
        import torchbridge.testing.survival as surv

        a = mismatch_survival(HAND_TIMES, HAND_EVENTS, t_max=8, n_boot=300, seed=4)
        monkeypatch.setattr(surv, "_BOOT_BLOCK_ELEMS", 8)
        b = mismatch_survival(HAND_TIMES, HAND_EVENTS, t_max=8, n_boot=300, seed=4)
        np.testing.assert_array_equal(a.low, b.low)
        np.testing.assert_array_equal(a.high, b.high)

    def test_matches_direct_resampling(self):
        # Recompute each resample by indexing the records and running the
        # Fraction reference: the weight-matrix shortcut must agree.
        n_boot, seed, t_max = 40, 11, 8
        c = mismatch_survival(HAND_TIMES, HAND_EVENTS, t_max, n_boot=n_boot, seed=seed)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(HAND_TIMES), size=(n_boot, len(HAND_TIMES)))
        boot = np.array(
            [
                [
                    float(x)
                    for x in _km_reference(
                        [HAND_TIMES[i] for i in row],
                        [HAND_EVENTS[i] for i in row],
                        t_max,
                    )
                ]
                for row in idx
            ]
        )
        low, high = np.quantile(boot, [0.025, 0.975], axis=0)
        np.testing.assert_allclose(c.low, low, atol=1e-12)
        np.testing.assert_allclose(c.high, high, atol=1e-12)

    def test_width_shrinks_as_inverse_sqrt_n(self):
        rng = np.random.default_rng(5)
        n, t_max = 50, 20
        times = rng.integers(1, t_max + 1, size=n)
        events = rng.random(n) < 0.8
        base = mismatch_survival(times, events, t_max, n_boot=4000, seed=0)
        quad = mismatch_survival(
            np.tile(times, 4), np.tile(events, 4), t_max, n_boot=4000, seed=0
        )
        np.testing.assert_allclose(quad.s, base.s, atol=1e-12)
        # Compare where the curve is away from 0 and 1.
        mid = (base.s > 0.2) & (base.s < 0.8)
        assert mid.sum() >= 3
        ratio = (quad.high - quad.low)[mid] / (base.high - base.low)[mid]
        assert np.median(ratio) == pytest.approx(0.5, abs=0.1)

    def test_level_widens_band(self):
        a = mismatch_survival(
            HAND_TIMES * 5, HAND_EVENTS * 5, 8, n_boot=2000, level=0.5
        )
        b = mismatch_survival(
            HAND_TIMES * 5, HAND_EVENTS * 5, 8, n_boot=2000, level=0.99
        )
        assert np.all(b.high - b.low >= a.high - a.low)

    def test_median_ci_brackets_median(self):
        c = mismatch_survival(HAND_TIMES * 10, HAND_EVENTS * 10, 8, n_boot=2000)
        assert c.median_time == 5
        assert c.median_low is not None
        assert c.median_low <= 5
        # Some resamples never reach 0.5 (S = 4/9 is close), so the upper end
        # may be beyond t_max.
        assert c.median_high is None or c.median_high >= 5


# ---------------------------------------------------------------------------
# Accessors and per-pair helper
# ---------------------------------------------------------------------------


class TestAccessors:
    def test_at(self):
        c = mismatch_survival(HAND_TIMES, HAND_EVENTS, t_max=8, n_boot=100)
        s, lo, hi = c.at(5)
        assert s == pytest.approx(4 / 9)
        assert lo == c.low[4] and hi == c.high[4]

    @pytest.mark.parametrize("bad", [0, 9, -1])
    def test_at_out_of_range(self, bad):
        c = mismatch_survival(HAND_TIMES, HAND_EVENTS, t_max=8, n_boot=10)
        with pytest.raises(ValueError):
            c.at(bad)

    def test_at_rejects_non_int(self):
        c = mismatch_survival(HAND_TIMES, HAND_EVENTS, t_max=8, n_boot=10)
        with pytest.raises(TypeError):
            c.at(2.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            c.at(True)

    def test_summary_default_steps(self):
        times = [40, 70, 128, 128]
        events = [True, True, False, False]
        c = mismatch_survival(times, events, t_max=128, n_boot=100)
        summ = c.summary()
        assert sorted(summ) == [32, 64, 128]
        assert summ[32][0] == 1.0
        assert summ[64][0] == pytest.approx(0.75)
        assert summ[128][0] == pytest.approx(0.5)
        # Steps beyond t_max are skipped.
        short = mismatch_survival([3], [False], t_max=50, n_boot=10)
        assert sorted(short.summary()) == [32]

    def test_by_pair(self):
        curves = mismatch_survival_by_pair(
            {
                "A10G-vs-L4": (HAND_TIMES, HAND_EVENTS),
                "A10G-vs-A10G": ([8] * 6, [False] * 6),
            },
            t_max=8,
            n_boot=50,
        )
        assert set(curves) == {"A10G-vs-L4", "A10G-vs-A10G"}
        assert all(isinstance(c, SurvivalCurve) for c in curves.values())
        assert curves["A10G-vs-L4"].label == "A10G-vs-L4"
        assert curves["A10G-vs-A10G"].median_time is None
        np.testing.assert_array_equal(curves["A10G-vs-L4"].t, curves["A10G-vs-A10G"].t)


# ---------------------------------------------------------------------------
# survival_record: EOS rules
# ---------------------------------------------------------------------------


class TestSurvivalRecord:
    def test_first_disagreement(self):
        assert survival_record([True, True, False, True, False]) == (3, True)

    def test_no_disagreement_censored_at_length(self):
        assert survival_record([True] * 128) == (128, False)

    def test_mismatch_at_step_one(self):
        assert survival_record([False, True]) == (1, True)

    def test_both_eos_same_step_censored(self):
        # Both end at step 37 with no mismatch: observed only up to 37.
        agree = [True] * 37 + [True] * 10
        assert survival_record(agree, eos_step_a=37, eos_step_b=37) == (37, False)

    def test_one_side_eos_is_mismatch(self):
        agree = [True] * 50
        assert survival_record(agree, eos_step_a=20) == (20, True)
        assert survival_record(agree, eos_step_b=20) == (20, True)

    def test_eos_at_different_steps_mismatch_at_first(self):
        agree = [True] * 50
        assert survival_record(agree, eos_step_a=30, eos_step_b=25) == (25, True)

    def test_disagreement_before_eos_wins(self):
        agree = [True, True, False] + [True] * 10
        assert survival_record(agree, eos_step_a=8, eos_step_b=8) == (3, True)
        assert survival_record(agree, eos_step_a=8) == (3, True)

    def test_disagreement_after_both_eos_ignored(self):
        agree = [True] * 5 + [False] * 5
        assert survival_record(agree, eos_step_a=4, eos_step_b=4) == (4, False)

    def test_inconsistent_both_eos_raises(self):
        agree = [True, True, False]
        with pytest.raises(ValueError, match="both devices emitted EOS"):
            survival_record(agree, eos_step_a=3, eos_step_b=3)

    def test_feeds_estimator(self):
        records = [
            survival_record([True, False, True]),
            survival_record([True, True, True], eos_step_a=2, eos_step_b=2),
            survival_record([True, True, True]),
        ]
        times, events = zip(*records, strict=True)
        c = mismatch_survival(list(times), list(events), t_max=3, n_boot=20)
        np.testing.assert_allclose(c.s, [1, 2 / 3, 2 / 3])

    @pytest.mark.parametrize(
        "agree, kwargs, exc",
        [
            ([], {}, ValueError),
            ([[True]], {}, ValueError),
            ([1, 0], {}, TypeError),
            ([True], {"eos_step_a": 0}, ValueError),
            ([True], {"eos_step_b": 2}, ValueError),
            ([True], {"eos_step_a": 1.0}, TypeError),
            ([True], {"eos_step_a": True}, TypeError),
        ],
    )
    def test_validation(self, agree, kwargs, exc):
        with pytest.raises(exc):
            survival_record(agree, **kwargs)


# ---------------------------------------------------------------------------
# mismatch_survival input validation
# ---------------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize(
        "times, events, t_max, kwargs, exc",
        [
            ([], [], 5, {}, ValueError),
            ([1, 2], [True], 5, {}, ValueError),
            ([[1]], [[True]], 5, {}, ValueError),
            ([0], [True], 5, {}, ValueError),
            ([6], [False], 5, {}, ValueError),
            ([1.0], [True], 5, {}, TypeError),
            ([1], [1], 5, {}, TypeError),
            ([1], [True], 0, {}, ValueError),
            ([1], [True], 5.0, {}, TypeError),
            ([1], [True], True, {}, TypeError),
            ([1], [True], 5, {"n_boot": 0}, ValueError),
            ([1], [True], 5, {"n_boot": 1.5}, TypeError),
            ([1], [True], 5, {"level": 1.0}, ValueError),
            ([1], [True], 5, {"level": 0.0}, ValueError),
            ([1], [True], 5, {"seed": 1.0}, TypeError),
        ],
    )
    def test_rejects(self, times, events, t_max, kwargs, exc):
        with pytest.raises(exc):
            mismatch_survival(times, events, t_max, **kwargs)
