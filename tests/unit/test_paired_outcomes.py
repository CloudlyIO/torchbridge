# SPDX-License-Identifier: Apache-2.0
"""Tests for torchbridge.testing.paired_outcomes (exact McNemar, Holm)."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from torchbridge.testing.paired_outcomes import (
    McNemarResult,
    holm,
    mcnemar_exact,
    mcnemar_p_chi2_cc,
    mcnemar_p_exact,
)

# (b, c, exact, chi-square uncorrected, chi-square continuity-corrected),
# the table in the issue, to 4 decimals.
ISSUE_TABLE = [
    (0, 6, 0.0312, 0.0143, 0.0412),
    (1, 9, 0.0215, 0.0114, 0.0269),
    (2, 8, 0.1094, 0.0578, 0.1138),
    (2, 9, 0.0654, 0.0348, 0.0704),
    (3, 12, 0.0352, 0.0201, 0.0389),
    (4, 13, 0.0490, 0.0290, 0.0523),
    (10, 25, 0.0167, 0.0112, 0.0180),
    (5, 5, 1.0000, 1.0000, 0.7518),
]


def _outcomes(n11: int, b: int, c: int, n00: int) -> tuple[list[bool], list[bool]]:
    """Paired outcomes with the given cell counts, interleaved (not sorted)."""
    pairs = (
        [(True, True)] * n11
        + [(True, False)] * b
        + [(False, True)] * c
        + [(False, False)] * n00
    )
    rng = np.random.default_rng(123)
    order = rng.permutation(len(pairs))
    pairs = [pairs[i] for i in order]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _brute_force_p(b: int, c: int) -> Fraction:
    """Sum of Binomial(b + c, 1/2) probabilities at least as extreme as b."""
    n = b + c
    if n == 0:
        return Fraction(1)
    observed = abs(b - n / 2)
    total = Fraction(0)
    for k in range(n + 1):
        if abs(k - n / 2) >= observed:
            total += Fraction(math.comb(n, k), 2**n)
    return total


class TestExactPValue:
    @pytest.mark.parametrize(("b", "c", "exact", "_chi2", "cc"), ISSUE_TABLE)
    def test_issue_table(self, b, c, exact, _chi2, cc):
        assert round(mcnemar_p_exact(b, c), 4) == pytest.approx(exact, abs=1e-12)
        assert round(mcnemar_p_chi2_cc(b, c), 4) == pytest.approx(cc, abs=1e-12)

    @pytest.mark.parametrize(("b", "c", "_exact", "chi2", "_cc"), ISSUE_TABLE)
    def test_issue_table_uncorrected_chi2_hand_check(self, b, c, _exact, chi2, _cc):
        # Column 4 of the table, recomputed here as an independent check of
        # the table itself (the module does not report this form).
        stat = (b - c) ** 2 / (b + c)
        assert round(math.erfc(math.sqrt(stat / 2)), 4) == pytest.approx(chi2)

    def test_hand_values(self):
        # (0, 6): 2 * 1/64 = 1/32.
        assert mcnemar_p_exact(0, 6) == 1 / 32
        # (1, 9): 2 * (1 + 10) / 1024 = 22/1024.
        assert mcnemar_p_exact(1, 9) == 22 / 1024

    def test_no_discordant(self):
        assert mcnemar_p_exact(0, 0) == 1.0
        assert mcnemar_p_chi2_cc(0, 0) == 1.0

    @pytest.mark.parametrize("k", [1, 2, 5, 17, 300])
    def test_b_equals_c_gives_one(self, k):
        assert mcnemar_p_exact(k, k) == 1.0

    def test_symmetric_in_b_and_c(self):
        for b in range(15):
            for c in range(15):
                assert mcnemar_p_exact(b, c) == mcnemar_p_exact(c, b)
                assert mcnemar_p_chi2_cc(b, c) == mcnemar_p_chi2_cc(c, b)

    def test_brute_force_all_counts_up_to_30(self):
        checked = 0
        for n in range(31):
            for b in range(n + 1):
                c = n - b
                expected = min(Fraction(1), _brute_force_p(b, c))
                assert mcnemar_p_exact(b, c) == float(expected), (b, c)
                checked += 1
        assert checked == 496

    def test_large_counts_converge_to_corrected_chi2(self):
        p_exact = mcnemar_p_exact(400, 450)
        p_cc = mcnemar_p_chi2_cc(400, 450)
        assert abs(p_exact - p_cc) == pytest.approx(5.8e-5, abs=0.1e-5)

    def test_no_underflow_at_large_counts(self):
        # 2^-5000 underflows a float; the integer sum does not.
        p = mcnemar_p_exact(2400, 2600)
        assert 0.0 < p < 0.01
        assert mcnemar_p_exact(0, 2000) == 0.0  # true value 2^-1999 < min float
        assert mcnemar_p_exact(2500, 2500) == 1.0

    def test_monotone_in_imbalance(self):
        ps = [mcnemar_p_exact(b, 40 - b) for b in range(21)]
        assert all(x <= y for x, y in zip(ps, ps[1:], strict=False))

    @pytest.mark.parametrize("bad", [-1, 1.5, True, "3"])
    def test_rejects_bad_counts(self, bad):
        with pytest.raises((TypeError, ValueError)):
            mcnemar_p_exact(bad, 3)
        with pytest.raises((TypeError, ValueError)):
            mcnemar_p_chi2_cc(3, bad)


class TestMcNemarExact:
    def test_counts_and_fields(self):
        a, b = _outcomes(n11=50, b=4, c=13, n00=33)
        r = mcnemar_exact(a, b, n_boot=500, seed=0)
        assert isinstance(r, McNemarResult)
        assert (r.n11, r.b, r.c, r.n00, r.n) == (50, 4, 13, 33, 100)
        assert round(r.p_exact, 4) == 0.0490
        assert round(r.p_chi2_cc, 4) == 0.0523
        assert r.diff == pytest.approx(-9 / 100)
        assert r.diff_low <= r.diff <= r.diff_high
        assert not r.no_discordant
        assert (r.n_boot, r.seed, r.level) == (500, 0, 0.95)

    def test_numpy_and_int_inputs(self):
        a, b = _outcomes(10, 2, 9, 5)
        r1 = mcnemar_exact(a, b, n_boot=200, seed=1)
        r2 = mcnemar_exact(np.array(a), np.array(b), n_boot=200, seed=1)
        r3 = mcnemar_exact([int(x) for x in a], [int(x) for x in b], n_boot=200, seed=1)
        assert r1 == r2 == r3

    def test_swap_negates_diff_and_keeps_p(self):
        a, b = _outcomes(30, 3, 12, 20)
        r = mcnemar_exact(a, b, n_boot=1000, seed=7)
        s = mcnemar_exact(b, a, n_boot=1000, seed=7)
        assert s.p_exact == r.p_exact
        assert s.p_chi2_cc == r.p_chi2_cc
        assert (s.b, s.c) == (r.c, r.b)
        assert s.diff == -r.diff
        # Same seed, same resampled prompts: the interval mirrors exactly.
        assert s.diff_low == pytest.approx(-r.diff_high)
        assert s.diff_high == pytest.approx(-r.diff_low)

    def test_b_equals_c(self):
        a, b = _outcomes(10, 5, 5, 10)
        r = mcnemar_exact(a, b, n_boot=200)
        assert r.p_exact == 1.0
        assert r.diff == 0.0
        assert not r.no_discordant

    def test_no_discordant_flag(self):
        a = [True, True, False, True]
        r = mcnemar_exact(a, list(a), n_boot=200)
        assert r.no_discordant
        assert r.p_exact == 1.0
        assert r.p_chi2_cc == 1.0
        assert (r.b, r.c, r.n11, r.n00) == (0, 0, 3, 1)
        assert r.diff == r.diff_low == r.diff_high == 0.0

    def test_bootstrap_is_seeded(self):
        a, b = _outcomes(40, 6, 14, 40)
        r1 = mcnemar_exact(a, b, n_boot=2000, seed=3)
        r2 = mcnemar_exact(a, b, n_boot=2000, seed=3)
        r3 = mcnemar_exact(a, b, n_boot=2000, seed=4)
        assert (r1.diff_low, r1.diff_high) == (r2.diff_low, r2.diff_high)
        assert (r1.diff_low, r1.diff_high) != (r3.diff_low, r3.diff_high)

    def test_bootstrap_interval_matches_reference(self):
        # Same draw order as the module: one block of n_boot x n indices.
        a, b = _outcomes(40, 6, 14, 40)
        r = mcnemar_exact(a, b, n_boot=3000, level=0.9, seed=11)
        d = np.array(a, dtype=np.int8) - np.array(b, dtype=np.int8)
        idx = np.random.default_rng(11).integers(0, d.size, size=(3000, d.size))
        lo, hi = np.quantile(d[idx].mean(axis=1), [0.05, 0.95])
        assert (r.diff_low, r.diff_high) == (lo, hi)

    def test_bootstrap_interval_width_is_sensible(self):
        # diff = (60 - 20) / 400 = 0.1; SE of the mean of d is about
        # sqrt((80/400 - 0.1^2) / 400) = 0.0218, so the 95% interval is
        # about 0.1 +- 0.043.
        a, b = _outcomes(200, 60, 20, 120)
        r = mcnemar_exact(a, b, n_boot=5000, seed=0)
        assert r.diff == pytest.approx(0.1)
        assert r.diff_low == pytest.approx(0.1 - 0.0427, abs=0.006)
        assert r.diff_high == pytest.approx(0.1 + 0.0427, abs=0.006)

    def test_bootstrap_blocks_large_n_boot(self, monkeypatch):
        import torchbridge.testing.paired_outcomes as po

        a, b = _outcomes(20, 3, 7, 10)
        monkeypatch.setattr(po, "_BOOT_BLOCK_ELEMS", 100)
        r = mcnemar_exact(a, b, n_boot=257, seed=0)
        assert r.diff_low <= r.diff <= r.diff_high

    def test_matching_prompt_ids_accepted(self):
        a, b = _outcomes(5, 1, 2, 2)
        ids = [f"p{i}" for i in range(len(a))]
        r = mcnemar_exact(a, b, prompt_ids_a=ids, prompt_ids_b=list(ids), n_boot=50)
        assert r.n == 10

    def test_misaligned_prompt_ids_raise(self):
        a, b = _outcomes(5, 1, 2, 2)
        ids = [f"p{i}" for i in range(len(a))]
        swapped = list(ids)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        with pytest.raises(ValueError, match="position 0"):
            mcnemar_exact(a, b, prompt_ids_a=ids, prompt_ids_b=swapped)

    def test_prompt_id_count_mismatch_raises(self):
        a, b = _outcomes(5, 1, 2, 2)
        ids = [f"p{i}" for i in range(len(a))]
        with pytest.raises(ValueError, match="do not match"):
            mcnemar_exact(a, b, prompt_ids_a=ids, prompt_ids_b=ids[:-1])

    def test_one_sided_prompt_ids_raise(self):
        a, b = _outcomes(5, 1, 2, 2)
        with pytest.raises(ValueError, match="both devices"):
            mcnemar_exact(a, b, prompt_ids_a=list(range(len(a))))

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="prompts"):
            mcnemar_exact([True, False], [True])

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="no prompts"):
            mcnemar_exact([], [])

    @pytest.mark.parametrize(
        "bad",
        [[0.0, 1.0], [0, 2], ["yes", "no"], [[True], [False]], "TF"],
    )
    def test_non_boolean_outcomes_raise(self, bad):
        with pytest.raises((TypeError, ValueError)):
            mcnemar_exact(bad, [True, False])

    @pytest.mark.parametrize(
        ("kwargs", "exc"),
        [
            ({"n_boot": 0}, ValueError),
            ({"n_boot": 1.5}, TypeError),
            ({"n_boot": True}, TypeError),
            ({"level": 1.0}, ValueError),
            ({"level": 0.0}, ValueError),
            ({"seed": 0.5}, TypeError),
        ],
    )
    def test_bad_bootstrap_args(self, kwargs, exc):
        with pytest.raises(exc):
            mcnemar_exact([True, False], [False, True], **kwargs)


class TestHolm:
    def test_outside_vector(self):
        # Sorted scaled values are 0.040, 0.033, 0.060, 0.600; the running
        # maximum lifts 0.033 to 0.040, and the output keeps input order.
        adj = holm([0.030, 0.010, 0.011, 0.600])
        assert adj == pytest.approx([0.060, 0.040, 0.040, 0.600], abs=1e-12)

    def test_hand_worked_four_tests(self):
        # m = 4: 0.01*4 = 0.04, 0.02*3 = 0.06, 0.03*2 = 0.06, 0.04*1 = 0.04
        # -> running max 0.04, 0.06, 0.06, 0.06.
        adj = holm([0.04, 0.03, 0.02, 0.01])
        assert adj == pytest.approx([0.06, 0.06, 0.06, 0.04], abs=1e-12)

    def test_caps_at_one(self):
        assert holm([0.5, 0.6, 0.9]) == [1.0, 1.0, 1.0]

    def test_single_and_empty(self):
        assert holm([0.03]) == [0.03]
        assert holm([]) == []

    def test_ties(self):
        assert holm([0.01, 0.01]) == pytest.approx([0.02, 0.02])

    def test_never_below_raw_and_order_preserving(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            p = rng.uniform(0, 1, size=rng.integers(1, 12)) ** 3
            adj = np.array(holm(p))
            assert np.all(adj >= p)
            assert np.all(adj <= 1.0)
            order = np.argsort(p, kind="stable")
            assert np.all(np.diff(adj[order]) >= 0)

    def test_matches_definition(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(0, 0.2, size=7)
        m = p.size
        srt = np.sort(p)
        expected_sorted = [
            min(1.0, max((m - j) * srt[j] for j in range(k + 1))) for k in range(m)
        ]
        adj = np.array(holm(p))
        assert np.sort(adj) == pytest.approx(expected_sorted)

    @pytest.mark.parametrize("bad", [[-0.1], [1.1], [float("nan")], [[0.1, 0.2]]])
    def test_rejects_bad(self, bad):
        with pytest.raises(ValueError):
            holm(bad)
