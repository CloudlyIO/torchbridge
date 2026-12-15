"""
Unit tests for torchbridge.testing.drift_metrics.

Three groups:
  - The three acceptance tests from issue #126: identical tensors
    give 0 everywhere; a one-ULP bf16 perturbation gives d_ulp = 1; cosine
    never exceeds 1.
  - Cross-validation: each metric checked against an independent computation
    (numpy.spacing, bit-level bf16 neighbours, a plain numpy softmax), not
    against the code under test.
  - Edge cases: shapes, non-finite values, zero vectors, tiny vocabularies.
All tests run on CPU.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from torchbridge.testing import drift_metrics as dm

pytestmark = pytest.mark.unit

VOCAB = 4096


def _logits(
    seed: int, dtype: torch.dtype = torch.float32, scale: float = 8.0
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(VOCAB, generator=g, dtype=torch.float64) * scale).to(dtype)


def _bf16_next_up_magnitude(t: torch.Tensor) -> torch.Tensor:
    """Next bf16 value away from zero, by stepping the raw bit pattern.

    bf16 is sign-magnitude, so +1 on the 16-bit pattern grows |v| by one ULP
    for either sign. Independent of drift_metrics.ulp.
    """
    assert t.dtype == torch.bfloat16
    return (t.view(torch.int16) + 1).view(torch.bfloat16)


# ── Acceptance tests from #126 ───────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_identical_tensors_give_zero_everywhere(dtype: torch.dtype) -> None:
    x = _logits(0, dtype)
    m = dm.step_metrics(x, x.clone(), dtype)
    assert m.d_abs == 0.0
    assert m.d_rel == 0.0
    assert m.d_ulp_max == 0.0
    assert m.d_ulp_median == 0.0
    assert m.d_topk == 0.0
    assert m.kl == 0.0
    assert m.js == 0.0
    assert m.top1_agree is True
    assert m.top5_overlap == 1.0
    assert m.finite is True


def test_one_ulp_bf16_perturbation_gives_d_ulp_one() -> None:
    x = _logits(1, torch.bfloat16)
    y = _bf16_next_up_magnitude(x)
    # Where y lands exactly on a power of two it starts a new binade whose
    # ULP is twice as large, so the step measures 0.5 by definition. Keep
    # only elements where both sides share a binade.
    _, ex = torch.frexp(x.double().abs())
    _, ey = torch.frexp(y.double().abs())
    keep = (ex == ey) & (x != 0)
    assert keep.sum() > VOCAB * 0.9
    ulp_max, ulp_median = dm.d_ulp(x[keep], y[keep], torch.bfloat16)
    assert ulp_max == 1.0
    assert ulp_median == 1.0


def test_one_ulp_step_into_next_binade_measures_half() -> None:
    # Largest bf16 below 2.0 is 1.9921875; one step up is exactly 2.0,
    # whose ULP is twice the old one.
    x = torch.tensor([1.9921875], dtype=torch.bfloat16)
    y = _bf16_next_up_magnitude(x)
    assert float(y) == 2.0
    assert dm.d_ulp(x, y, torch.bfloat16) == (0.5, 0.5)


def test_cosine_never_exceeds_one() -> None:
    # Near-parallel, large-magnitude vectors are where rounding pushes a
    # naive cosine above 1 (the old tables showed 1.000002).
    for seed in range(50):
        x = _logits(seed, torch.float32, scale=1e4)
        y = x + _logits(seed + 1000, torch.float32, scale=1e-3)
        for a, b in ((x, y), (x, x), (y, x)):
            c = dm.cosine(a, b)
            assert c <= 1.0
            assert c >= -1.0


# ── Cross-validation against independent computations ────────────────────────


@pytest.mark.parametrize(
    ("torch_dtype", "np_dtype"),
    [
        (torch.float16, np.float16),
        (torch.float32, np.float32),
        (torch.float64, np.float64),
    ],
)
def test_ulp_matches_numpy_spacing(torch_dtype: torch.dtype, np_dtype: type) -> None:
    fi = torch.finfo(torch_dtype)
    special = [
        0.0,
        fi.tiny,
        fi.tiny * fi.eps,
        fi.tiny * 3.5,
        1.0,
        2.0,
        0.5,
        1.5,
        1024.0,
    ]
    rand = (_logits(2, torch.float64, scale=100.0)).tolist()
    values = torch.tensor(special + rand, dtype=torch.float64)
    ours = dm.ulp(values, torch_dtype).numpy()
    rounded = values.to(torch_dtype).abs().numpy().astype(np_dtype)
    expected = np.spacing(rounded).astype(np.float64)
    np.testing.assert_array_equal(ours, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_ulp_at_format_max_is_the_binade_spacing(dtype: torch.dtype) -> None:
    # numpy.spacing(max) is inf (the next value overflows). A logit at the
    # top of the range still has a well-defined spacing: the gap to its
    # lower neighbour, eps * 2**floor(log2 max).
    fi = torch.finfo(dtype)
    top = torch.tensor([fi.max], dtype=dtype)
    below = (top.view(torch.int16 if fi.bits == 16 else torch.int32) - 1).view(dtype)
    expected = float(top.double() - below.double())
    assert dm.ulp(top, dtype).item() == expected


def test_ulp_bf16_matches_bit_level_neighbour() -> None:
    x = _logits(3, torch.bfloat16, scale=50.0).abs()
    x = x[x > 0]
    expected = _bf16_next_up_magnitude(x).double() - x.double()
    ours = dm.ulp(x, torch.bfloat16)
    finite = torch.isfinite(expected)
    assert torch.equal(ours[finite], expected[finite])


def test_ulp_bf16_known_values() -> None:
    # bf16 has 8 significant bits: spacing at 1.0 is 2**-7, at 8.0 is 2**-4.
    v = torch.tensor([1.0, 1.5, 8.0, 9.0, 0.25])
    got = dm.ulp(v, torch.bfloat16).tolist()
    assert got == [2.0**-7, 2.0**-7, 2.0**-4, 2.0**-4, 2.0**-9]


def test_ulp_non_finite_is_nan() -> None:
    got = dm.ulp(torch.tensor([math.inf, math.nan, 1.0]), torch.float32)
    assert math.isnan(got[0]) and math.isnan(got[1]) and got[2] == 2.0**-23


def _np_log_softmax(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float64)
    s = v - v.max()
    return s - np.log(np.exp(s).sum())


@pytest.mark.parametrize("seed", range(5))
def test_kl_js_match_numpy(seed: int) -> None:
    x = _logits(seed, torch.float32)
    r = _logits(seed + 100, torch.float32)
    kl, js = dm.kl_js(x, r)

    lp = _np_log_softmax(r.numpy())
    lq = _np_log_softmax(x.numpy())
    p, q = np.exp(lp), np.exp(lq)
    m = 0.5 * (p + q)
    kl_np = float(np.sum(p * (lp - lq)))
    js_np = 0.5 * float(np.sum(p * np.log(p / m))) + 0.5 * float(
        np.sum(q * np.log(q / m))
    )

    assert kl == pytest.approx(kl_np, rel=1e-10)
    assert js == pytest.approx(js_np, rel=1e-10)
    assert 0.0 <= js <= math.log(2.0)


def test_kl_direction_is_ref_to_x() -> None:
    ref = torch.tensor([3.0, 0.0, 0.0])
    x = torch.tensor([0.0, 0.0, 0.0])
    p = np.exp(_np_log_softmax(ref.numpy()))
    q = np.full(3, 1 / 3)
    expected = float(np.sum(p * np.log(p / q)))
    assert dm.kl_js(x, ref)[0] == pytest.approx(expected, rel=1e-12)
    assert dm.kl_js(ref, x)[0] != pytest.approx(expected, rel=1e-3)


def test_cosine_matches_numpy() -> None:
    x = _logits(7, torch.float32)
    r = _logits(8, torch.float32)
    xn, rn = x.double().numpy(), r.double().numpy()
    expected = float(xn @ rn / (np.linalg.norm(xn) * np.linalg.norm(rn)))
    assert dm.cosine(x, r) == pytest.approx(expected, rel=1e-12)


def test_d_abs_d_rel_d_topk_hand_computed() -> None:
    ref = torch.tensor([10.0, -20.0, 5.0, 1.0, 0.0])
    x = torch.tensor([10.5, -20.0, 5.0, 4.0, 0.0])
    assert dm.d_abs(x, ref) == 3.0
    assert dm.d_rel(x, ref) == pytest.approx(3.0 / 20.0)
    # ref top-2 ids are 0 (10.0) and 2 (5.0); only id 0 differs, by 0.5.
    assert dm.d_topk(x, ref, k=2) == 0.5


def test_top1_and_top5_overlap() -> None:
    ref = torch.arange(10, dtype=torch.float32)  # top-5 ids 9..5, top-1 = 9
    x = ref.clone()
    x[9] = -1.0  # x top-5 ids 8..4, top-1 = 8
    assert dm.top1_agree(x, ref) is False
    assert dm.topk_overlap(x, ref, 5) == pytest.approx(4 / 5)


def test_margin() -> None:
    assert dm.margin(torch.tensor([1.0, 5.0, 3.5])) == 1.5
    assert dm.margin(torch.tensor([2.0, 2.0])) == 0.0
    assert dm.margin(torch.tensor([7.0])) == math.inf


def test_step_metrics_matches_individual_functions() -> None:
    x = _logits(11, torch.bfloat16)
    r = _logits(11, torch.float64) + 0.01
    m = dm.step_metrics(x, r, torch.bfloat16)
    assert m.d_abs == dm.d_abs(x, r)
    assert m.d_rel == dm.d_rel(x, r)
    assert (m.d_ulp_max, m.d_ulp_median) == dm.d_ulp(x, r, torch.bfloat16)
    assert m.d_topk == dm.d_topk(x, r)
    assert (m.kl, m.js) == dm.kl_js(x, r)
    assert m.ref_margin == dm.margin(r)
    assert m.ref_max_abs == float(r.abs().max())
    assert m.compute_dtype == "bfloat16"
    d = m.to_dict()
    assert set(d) >= {"d_abs", "d_rel", "d_ulp_max", "kl", "js", "ref_margin"}


# ── Edge cases ───────────────────────────────────────────────────────────────


def test_batch_of_one_is_accepted() -> None:
    x = _logits(12)
    assert dm.d_abs(x.unsqueeze(0), x) == 0.0


@pytest.mark.parametrize("shape", [(2, 8), (1, 2, 8), ()])
def test_bad_shapes_are_refused(shape: tuple[int, ...]) -> None:
    t = torch.zeros(shape)
    with pytest.raises(ValueError):
        dm.d_abs(t, t)


def test_vocab_mismatch_is_refused() -> None:
    with pytest.raises(ValueError, match="vocab size differs"):
        dm.d_abs(torch.zeros(4), torch.zeros(5))


def test_integer_input_is_refused() -> None:
    with pytest.raises(TypeError):
        dm.d_abs(torch.zeros(4, dtype=torch.int64), torch.zeros(4))


def test_non_finite_step_is_flagged_not_silently_scored() -> None:
    x = _logits(13)
    y = x.clone()
    y[5] = math.inf
    m = dm.step_metrics(y, x, torch.float32)
    assert m.finite is False
    assert math.isnan(m.d_abs) and math.isnan(m.kl)
    assert m.top1_agree is False


def test_zero_reference() -> None:
    z = torch.zeros(4)
    assert dm.d_rel(z, z) == 0.0
    assert dm.d_rel(torch.ones(4), z) == math.inf
    assert math.isnan(dm.cosine(z, torch.ones(4)))


def test_unsupported_ulp_dtype() -> None:
    with pytest.raises(ValueError):
        dm.ulp(torch.ones(2), torch.int32)


# ── d_ulp_at_max ─────────────────────────────────────────────────────────────


def test_d_ulp_at_max_hand_computed() -> None:
    # Largest |logit| is 20.0 -> bf16 binade [16, 32), ULP 2**-3 = 0.125.
    # d_abs is 0.5 -> 4 ULP at the top of the range.
    ref = torch.tensor([20.0, 1.0, 0.001])
    x = torch.tensor([20.0, 1.5, 0.001])
    assert dm.d_ulp_at_max(x, ref, torch.bfloat16) == 4.0


def test_d_ulp_at_max_one_ulp_at_the_largest_logit() -> None:
    x = torch.tensor([3.0, 17.0, -0.5], dtype=torch.bfloat16)
    y = x.clone()
    y[1] = _bf16_next_up_magnitude(x[1:2])[0]  # 17.0 -> next bf16 up
    assert dm.d_ulp_at_max(x, y, torch.bfloat16) == 1.0


def test_d_ulp_at_max_is_not_inflated_by_near_zero_logits() -> None:
    # A tiny absolute difference on a near-zero logit blows up the per-element
    # d_ulp_max but barely moves d_ulp_at_max.
    ref = torch.tensor([16.0, 1e-6], dtype=torch.float64)
    x = torch.tensor([16.0, 2e-6], dtype=torch.float64)
    assert dm.d_ulp(x, ref, torch.float32)[0] > 1000
    assert dm.d_ulp_at_max(x, ref, torch.float32) < 1.0


def test_step_metrics_carries_d_ulp_at_max() -> None:
    x = _logits(21, torch.bfloat16)
    r = _logits(21, torch.float64) + 0.01
    assert dm.step_metrics(x, r, torch.bfloat16).d_ulp_at_max == dm.d_ulp_at_max(
        x, r, torch.bfloat16
    )
