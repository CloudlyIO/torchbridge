# SPDX-License-Identifier: Apache-2.0
"""Tests for the TrajectoryRecord file format (torchbridge.testing.trajectory)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import torchbridge.testing as tb_testing
from torchbridge.testing.trace_validator import (
    MultiStepTracer,
    SplitTraceRecord,
    compare_records,
)
from torchbridge.testing.trajectory import (
    CONVERTED_HASH_DTYPE,
    HEADER_FIELDS,
    NO_TOKEN_FED,
    SELF_ARGMAX,
    TRAJECTORY_MODES,
    TRAJECTORY_SCHEMA,
    TRAJECTORY_SCHEMA_VERSION,
    TrajectoryFormatError,
    TrajectoryRecord,
    TrajectorySteps,
    load_trajectory,
    logits_sha256,
    make_header,
    reference_token_source,
    token_list_sha256,
    validate_header,
)

SHA = "ab" * 32


def _header(**overrides):
    kwargs = {
        "device": "cuda:NVIDIA H100",
        "dtype": "bfloat16",
        "mode": "forced_cached",
        "top_k": 4,
        "logits_hash_dtype": "bfloat16",
        "token_source": reference_token_source([5, 6, 7]),
        "model_id": "Qwen/Qwen3-0.6B",
        "model_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "model_fingerprint": "0123456789abcdef",
        "prompt_id": "gsm8k-0042",
        "prompt_sha256": SHA,
        "chat_template_sha256": "cd" * 32,
        "env": {"torch": "2.15.0", "transformers": "5.27.0"},
    }
    kwargs.update(overrides)
    return make_header(**kwargs)


def _logits(steps=5, vocab=11, dtype=torch.bfloat16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(steps, vocab, generator=g) * 4).to(dtype)


def _record(steps=5, vocab=11, dtype=torch.bfloat16, top_k=4, **header):
    logits = _logits(steps, vocab, dtype)
    fed = [NO_TOKEN_FED] + list(range(1, steps))
    s = TrajectorySteps.from_logits(logits, fed, top_k=top_k)
    return TrajectoryRecord(_header(top_k=s.topk_ids.shape[1], **header), s), logits


def _bits(t: torch.Tensor) -> torch.Tensor:
    """Raw bit pattern, so NaN payloads and -0.0 compare exactly."""
    return t.contiguous().view(torch.uint8)


def _assert_records_identical(a: TrajectoryRecord, b: TrajectoryRecord) -> None:
    assert a.header == b.header
    for name in (
        "fed_token",
        "argmax_token",
        "topk_ids",
        "topk_logits",
        "logsumexp",
        "margin",
        "max_abs_logit",
        "logits_sha256",
    ):
        x, y = getattr(a.steps, name), getattr(b.steps, name)
        assert x.dtype == y.dtype, name
        assert x.shape == y.shape, name
        assert torch.equal(_bits(x), _bits(y)), name


class _NotATensor:
    """An arbitrary picklable object, which weights_only loading must refuse."""


def _save_raw(payload, path: Path) -> Path:
    torch.save(payload, path)
    return path


# ── Header ───────────────────────────────────────────────────────────────────


class TestHeader:
    def test_make_header_fills_every_key(self):
        h = _header()
        assert tuple(h) == HEADER_FIELDS
        assert h["schema"] == TRAJECTORY_SCHEMA == "torchbridge.trajectory"
        assert h["schema_version"] == TRAJECTORY_SCHEMA_VERSION == 1

    def test_unknown_values_default_to_none_not_guessed(self):
        h = make_header(
            device="cpu", dtype="float32", mode="recompute", top_k=1,
            logits_hash_dtype="float32",
        )  # fmt: skip
        for key in (
            "model_id",
            "model_revision",
            "model_fingerprint",
            "prompt_id",
            "prompt_sha256",
            "chat_template_sha256",
        ):
            assert h[key] is None
        assert h["token_source"] == SELF_ARGMAX
        assert h["env"] == {}

    def test_env_is_copied(self):
        env = {"torch": "2.15"}
        h = _header(env=env)
        env["torch"] = "changed"
        assert h["env"]["torch"] == "2.15"

    @pytest.mark.parametrize("mode", TRAJECTORY_MODES)
    def test_every_mode_accepted(self, mode):
        assert _header(mode=mode)["mode"] == mode

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("mode", "legacy", "mode is"),
            ("mode", "", "mode is"),
            ("token_source", "ref:abc", "token_source"),
            ("token_source", "ref:" + "AB" * 32, "token_source"),
            ("token_source", "argmax", "token_source"),
            ("token_source", None, "token_source"),
            ("top_k", 0, "top_k"),
            ("top_k", -3, "top_k"),
            ("top_k", True, "top_k"),
            ("top_k", 4.0, "top_k"),
            ("device", "", "device"),
            ("device", None, "device"),
            ("dtype", 16, "dtype"),
            ("logits_hash_dtype", None, "logits_hash_dtype"),
            ("model_id", "", "model_id"),
            ("model_revision", 3, "model_revision"),
            ("model_fingerprint", b"x", "model_fingerprint"),
            ("prompt_id", 42, "prompt_id"),
            ("prompt_sha256", "ab" * 31, "prompt_sha256"),
            ("prompt_sha256", "AB" * 32, "prompt_sha256"),
            ("chat_template_sha256", "zz" * 32, "chat_template_sha256"),
            ("env", {"torch": 2}, "env"),
            ("env", {1: "x"}, "env"),
            ("env", [("a", "b")], "env"),
        ],
    )
    def test_invalid_field_rejected(self, field, value, match):
        h = _header()
        h[field] = value
        with pytest.raises(TrajectoryFormatError, match=match):
            validate_header(h)

    def test_missing_key_named(self):
        h = _header()
        del h["prompt_sha256"]
        with pytest.raises(TrajectoryFormatError, match="missing keys: prompt_sha256"):
            validate_header(h)

    def test_unknown_key_named(self):
        h = _header()
        h["full_logits"] = None
        with pytest.raises(TrajectoryFormatError, match="unknown keys: full_logits"):
            validate_header(h)

    def test_wrong_schema(self):
        h = _header()
        h["schema"] = "torchbridge.split"
        with pytest.raises(TrajectoryFormatError, match="schema is"):
            validate_header(h)

    def test_not_a_dict(self):
        with pytest.raises(TrajectoryFormatError, match="must be a dict"):
            validate_header([])

    def test_make_header_validates(self):
        with pytest.raises(TrajectoryFormatError, match="mode"):
            _header(mode="greedy")


# ── Token source and hashes ──────────────────────────────────────────────────


class TestHashes:
    def test_token_list_hash_is_int32_little_endian(self):
        data = b"".join(i.to_bytes(4, "little", signed=True) for i in (1, 2, 300))
        assert token_list_sha256([1, 2, 300]) == hashlib.sha256(data).hexdigest()

    def test_token_list_hash_container_independent(self):
        a = token_list_sha256([3, 1, 4])
        assert token_list_sha256(torch.tensor([[3, 1, 4]])) == a
        assert token_list_sha256(torch.tensor([3, 1, 4], dtype=torch.int32)) == a
        assert token_list_sha256([3, 1, 5]) != a

    def test_reference_token_source_format(self):
        src = reference_token_source([1, 2])
        assert src == "ref:" + token_list_sha256([1, 2])
        validate_header(_header(token_source=src))

    @pytest.mark.parametrize("bad", [[-1], [2**31]])
    def test_token_list_hash_range(self, bad):
        with pytest.raises(ValueError):
            token_list_sha256(bad)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_logits_hash_is_raw_bytes_in_dtype(self, dtype):
        v = _logits(1, 9, dtype)[0]
        raw = v.view(torch.uint8).numpy().tobytes()
        assert len(raw) == 9 * v.element_size()
        assert logits_sha256(v) == hashlib.sha256(raw).digest()

    def test_logits_hash_depends_on_dtype(self):
        v = _logits(1, 9, torch.float32)[0]
        assert logits_sha256(v) != logits_sha256(v.double())

    def test_logits_hash_of_non_contiguous_view(self):
        m = _logits(4, 6, torch.float32)
        col = m[:, 1]
        assert not col.is_contiguous()
        assert logits_sha256(col) == logits_sha256(col.clone())


# ── Step columns ─────────────────────────────────────────────────────────────


class TestFromLogits:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_column_dtypes_and_shapes(self, dtype):
        s = TrajectorySteps.from_logits(_logits(5, 11, dtype), [-1, 1, 2, 3, 4], 4)
        assert len(s) == 5
        assert s.fed_token.dtype == torch.int32 and s.fed_token.shape == (5,)
        assert s.argmax_token.dtype == torch.int32 and s.argmax_token.shape == (5,)
        assert s.topk_ids.dtype == torch.int32 and s.topk_ids.shape == (5, 4)
        assert s.topk_logits.dtype == dtype and s.topk_logits.shape == (5, 4)
        for name in ("logsumexp", "margin", "max_abs_logit"):
            col = getattr(s, name)
            assert col.dtype == torch.float64 and col.shape == (5,), name
        assert s.logits_sha256.dtype == torch.uint8
        assert s.logits_sha256.shape == (5, 32)

    def test_values_match_full_logits(self):
        logits = _logits(6, 13, torch.bfloat16)
        s = TrajectorySteps.from_logits(logits, [-1] * 6, 5)
        wide = logits.double()
        for i in range(6):
            row = logits[i]
            assert int(s.argmax_token[i]) == int(row.argmax())
            assert torch.equal(s.topk_logits[i], row[s.topk_ids[i].long()])
            assert torch.equal(
                s.topk_logits[i], row.topk(5).values
            )  # sorted, highest first
            assert s.logsumexp[i].item() == torch.logsumexp(wide[i], 0).item()
            top2 = wide[i].topk(2).values
            assert s.margin[i].item() == (top2[0] - top2[1]).item()
            assert s.max_abs_logit[i].item() == wide[i].abs().max().item()
            assert bytes(s.logits_sha256[i].tolist()) == logits_sha256(row)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_topk_and_logsumexp_reproduce_log_softmax(self, dtype):
        logits = _logits(8, 50, dtype, seed=3)
        s = TrajectorySteps.from_logits(logits, [-1] * 8, 10)
        ref = torch.log_softmax(logits.double(), dim=-1)
        got = s.topk_logits.double() - s.logsumexp[:, None]
        want = ref.gather(1, s.topk_ids.long())
        # Within 1 ULP in fp64, of the larger operand of the subtraction: the
        # two sides differ only in how log-sum-exp was rounded internally.
        scale = torch.maximum(want.abs(), s.logsumexp[:, None].abs())
        ulp = torch.nextafter(scale, torch.full_like(scale, math.inf)) - scale
        assert torch.all((got - want).abs() <= ulp)

    def test_margin_uses_full_vector_even_with_top_k_one(self):
        logits = torch.tensor([[1.0, 3.0, 2.5]])
        s = TrajectorySteps.from_logits(logits, [-1], top_k=1)
        assert s.topk_ids.shape == (1, 1)
        assert s.margin.item() == 0.5

    def test_top_k_clamped_to_vocab(self):
        s = TrajectorySteps.from_logits(_logits(2, 3, torch.float32), [-1, 0], 256)
        assert s.topk_ids.shape == (2, 3)

    def test_list_of_vectors_and_batch_of_one(self):
        logits = _logits(3, 7, torch.float32)
        a = TrajectorySteps.from_logits(logits, [-1, 1, 2], 3)
        b = TrajectorySteps.from_logits(list(logits), [-1, 1, 2], 3)
        c = TrajectorySteps.from_logits([r[None] for r in logits], [-1, 1, 2], 3)
        for name in ("topk_ids", "topk_logits", "logsumexp", "logits_sha256"):
            assert torch.equal(getattr(a, name), getattr(b, name))
            assert torch.equal(getattr(a, name), getattr(c, name))

    def test_single_vector_is_one_step(self):
        s = TrajectorySteps.from_logits(torch.tensor([0.0, 1.0]), [-1], 2)
        assert len(s) == 1

    def test_empty(self):
        s = TrajectorySteps.from_logits([], [], 8)
        assert len(s) == 0
        assert s.topk_ids.shape == (0, 8)
        assert s.logits_sha256.shape == (0, 32)
        s.validate(top_k=8)

    def test_empty_tensor_keeps_dtype(self):
        s = TrajectorySteps.from_logits(torch.empty(0, 10, dtype=torch.float16), [], 4)
        assert s.topk_logits.dtype == torch.float16

    @pytest.mark.parametrize(
        ("logits", "fed", "match"),
        [
            (torch.zeros(2, 5), [-1], "fed tokens"),
            (torch.zeros(2, 5), [-1, -2], "fed tokens"),
            (torch.zeros(2, 5), [-1, 2**31], "fed tokens"),
            (torch.zeros(1, 1), [-1], "at least 2"),
            (torch.zeros(1, 4, dtype=torch.int64), [-1], "floating"),
            ([torch.zeros(2, 4)], [-1], r"\[1, vocab\]"),
            ([torch.zeros(4), torch.zeros(5)], [-1, 0], "one size"),
            ([torch.zeros(4), torch.zeros(4).double()], [-1, 0], "one size"),
            (["x"], [-1], "tensors"),
        ],
    )
    def test_rejects_bad_input(self, logits, fed, match):
        with pytest.raises(ValueError, match=match):
            TrajectorySteps.from_logits(logits, fed, 2)

    @pytest.mark.parametrize("top_k", [0, -1, True, 2.0])
    def test_rejects_bad_top_k(self, top_k):
        with pytest.raises(ValueError, match="top_k"):
            TrajectorySteps.from_logits(torch.zeros(1, 4), [-1], top_k)

    def test_nan_and_inf_are_kept_not_rejected(self):
        logits = torch.tensor(
            [
                [0.0, float("nan"), 1.0, 2.0],
                [float("inf"), 0.0, 1.0, 2.0],
                [float("-inf"), 0.0, 1.0, 2.0],
            ]
        )
        s = TrajectorySteps.from_logits(logits, [-1, 0, 0], 4)
        assert math.isnan(s.logsumexp[0].item())
        assert s.logsumexp[1].item() == math.inf
        assert s.max_abs_logit[1].item() == math.inf
        assert s.max_abs_logit[2].item() == math.inf
        assert s.margin[1].item() == math.inf
        assert torch.isnan(s.topk_logits[0]).any()
        s.validate(top_k=4)


class TestStepsValidate:
    def _steps(self):
        return TrajectorySteps.from_logits(_logits(3, 6), [-1, 0, 1], 4)

    @pytest.mark.parametrize(
        "name",
        ["fed_token", "argmax_token", "topk_ids", "logsumexp", "margin",
         "max_abs_logit", "logits_sha256"],
    )  # fmt: skip
    def test_wrong_dtype(self, name):
        s = self._steps()
        setattr(s, name, getattr(s, name).to(torch.float16))
        with pytest.raises(TrajectoryFormatError, match=f"steps.{name} must be"):
            s.validate()

    def test_topk_logits_must_be_floating(self):
        s = self._steps()
        s.topk_logits = s.topk_logits.to(torch.int32)
        with pytest.raises(TrajectoryFormatError, match="floating point"):
            s.validate()

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("argmax_token", torch.zeros(2, dtype=torch.int32)),
            ("margin", torch.zeros(3, 1, dtype=torch.float64)),
            ("topk_ids", torch.zeros(3, dtype=torch.int32)),
            ("logits_sha256", torch.zeros(3, 31, dtype=torch.uint8)),
            ("topk_logits", torch.zeros(4, 4, dtype=torch.bfloat16)),
        ],
    )
    def test_wrong_shape(self, name, value):
        s = self._steps()
        setattr(s, name, value)
        with pytest.raises(TrajectoryFormatError, match=f"steps.{name} has shape"):
            s.validate()

    def test_scalar_fed_token(self):
        s = self._steps()
        s.fed_token = torch.tensor(1, dtype=torch.int32)
        with pytest.raises(TrajectoryFormatError, match="fed_token has shape"):
            s.validate()

    def test_not_a_tensor(self):
        s = self._steps()
        s.margin = [0.0, 0.0, 0.0]
        with pytest.raises(TrajectoryFormatError, match="must be a tensor"):
            s.validate()

    def test_topk_width_mismatch(self):
        s = self._steps()
        s.topk_logits = s.topk_logits[:, :3]
        with pytest.raises(TrajectoryFormatError, match="keeps"):
            s.validate()

    def test_header_top_k_mismatch(self):
        with pytest.raises(TrajectoryFormatError, match="header top_k is 5"):
            self._steps().validate(top_k=5)

    def test_token_ranges(self):
        s = self._steps()
        s.fed_token[0] = -2
        with pytest.raises(TrajectoryFormatError, match="fed_token must be >="):
            s.validate()
        s = self._steps()
        s.argmax_token[1] = -1
        with pytest.raises(TrajectoryFormatError, match="argmax_token has a negative"):
            s.validate()
        s = self._steps()
        s.topk_ids[0, 0] = -1
        with pytest.raises(TrajectoryFormatError, match="topk_ids has a negative"):
            s.validate()

    def test_no_token_fed_allowed_anywhere(self):
        s = self._steps()
        s.fed_token[:] = NO_TOKEN_FED
        s.validate()


# ── Save / load ──────────────────────────────────────────────────────────────


class TestRoundTrip:
    @pytest.mark.parametrize(
        "dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64]
    )
    def test_every_field_exact(self, tmp_path, dtype):
        rec, _ = _record(dtype=dtype)
        path = tmp_path / "t.pt"
        rec.save(path)
        loaded = TrajectoryRecord.load(path)
        _assert_records_identical(rec, loaded)
        assert loaded.steps.topk_logits.dtype == dtype
        assert loaded.num_steps == 5

    def test_load_trajectory_and_str_path(self, tmp_path):
        rec, _ = _record()
        rec.save(str(tmp_path / "t.pt"))
        _assert_records_identical(rec, load_trajectory(str(tmp_path / "t.pt")))

    def test_loads_with_plain_weights_only(self, tmp_path):
        rec, _ = _record()
        rec.save(tmp_path / "t.pt")
        payload = torch.load(tmp_path / "t.pt", weights_only=True)
        assert set(payload) == set(HEADER_FIELDS) | {"steps"}
        assert payload["schema"] == TRAJECTORY_SCHEMA

    def test_nan_inf_and_signed_zero_bit_exact(self, tmp_path):
        rec, _ = _record(dtype=torch.float32)
        special = torch.tensor(
            [float("nan"), float("inf"), float("-inf"), -0.0], dtype=torch.float32
        )
        rec.steps.topk_logits[0] = special
        rec.steps.margin[1] = float("nan")
        rec.steps.logsumexp[2] = float("inf")
        rec.steps.max_abs_logit[3] = -0.0
        rec.save(tmp_path / "t.pt")
        _assert_records_identical(rec, TrajectoryRecord.load(tmp_path / "t.pt"))

    def test_subnormal_and_extreme_floats_exact(self, tmp_path):
        rec, _ = _record(dtype=torch.float64)
        rec.steps.margin[:] = torch.tensor(
            [5e-324, 1.7976931348623157e308, 0.1, 1 / 3, -2.2250738585072014e-308],
            dtype=torch.float64,
        )
        rec.save(tmp_path / "t.pt")
        _assert_records_identical(rec, TrajectoryRecord.load(tmp_path / "t.pt"))

    def test_empty_steps_round_trip(self, tmp_path):
        s = TrajectorySteps.from_logits([], [], 4)
        rec = TrajectoryRecord(_header(top_k=4), s)
        rec.save(tmp_path / "e.pt")
        loaded = TrajectoryRecord.load(tmp_path / "e.pt")
        assert loaded.num_steps == 0
        _assert_records_identical(rec, loaded)

    def test_none_header_values_round_trip(self, tmp_path):
        rec, _ = _record(model_id=None, model_revision=None, prompt_sha256=None, env={})
        rec.save(tmp_path / "t.pt")
        loaded = TrajectoryRecord.load(tmp_path / "t.pt")
        assert loaded.header["model_id"] is None
        assert loaded.header["prompt_sha256"] is None
        assert loaded.header == rec.header

    def test_view_saves_only_its_elements(self, tmp_path):
        big = _logits(5, 2000, torch.float32)
        s = TrajectorySteps.from_logits(big, [-1, 1, 2, 3, 4], 4)
        s.topk_logits = big[:, :4]  # a view into a 5 x 2000 storage
        TrajectoryRecord(_header(top_k=4), s).save(tmp_path / "v.pt")
        assert (tmp_path / "v.pt").stat().st_size < 5 * 2000 * 4

    def test_save_creates_dirs_and_leaves_no_temp(self, tmp_path):
        rec, _ = _record()
        path = tmp_path / "a" / "b" / "t.pt"
        rec.save(path)
        assert path.exists()
        assert [p.name for p in path.parent.iterdir()] == ["t.pt"]

    def test_save_validates_first(self, tmp_path):
        rec, _ = _record()
        rec.header["mode"] = "bogus"
        with pytest.raises(TrajectoryFormatError, match="mode"):
            rec.save(tmp_path / "t.pt")
        assert not list(tmp_path.iterdir())

    def test_save_rejects_top_k_mismatch(self, tmp_path):
        rec, _ = _record()
        rec.header["top_k"] = 7
        with pytest.raises(TrajectoryFormatError, match="top_k"):
            rec.save(tmp_path / "t.pt")

    def test_failed_write_keeps_previous_file(self, tmp_path, monkeypatch):
        rec, _ = _record()
        path = tmp_path / "t.pt"
        rec.save(path)
        before = path.read_bytes()

        def boom(*a, **k):
            raise OSError("disk full")

        monkeypatch.setattr(torch, "save", boom)
        with pytest.raises(OSError, match="disk full"):
            rec.save(path)
        assert path.read_bytes() == before
        assert [p.name for p in tmp_path.iterdir()] == ["t.pt"]


class TestLoadRejects:
    def _payload(self):
        rec, _ = _record()
        return rec.to_dict()

    def test_newer_version_says_upgrade(self, tmp_path):
        p = self._payload()
        p["schema_version"] = TRAJECTORY_SCHEMA_VERSION + 1
        p["new_field"] = 1  # a newer file may add keys; version is checked first
        path = _save_raw(p, tmp_path / "v2.pt")
        with pytest.raises(TrajectoryFormatError, match="v2.*upgrade TorchBridge"):
            load_trajectory(path)
        with pytest.raises(TrajectoryFormatError, match="upgrade"):
            TrajectoryRecord.load(path)

    @pytest.mark.parametrize("version", [0, -1, "1", 1.0, True, None])
    def test_malformed_version(self, tmp_path, version):
        p = self._payload()
        p["schema_version"] = version
        with pytest.raises(TrajectoryFormatError, match="schema_version"):
            load_trajectory(_save_raw(p, tmp_path / "t.pt"))

    def test_missing_version(self, tmp_path):
        p = self._payload()
        del p["schema_version"]
        with pytest.raises(TrajectoryFormatError, match="schema_version"):
            load_trajectory(_save_raw(p, tmp_path / "t.pt"))

    def test_unknown_schema(self, tmp_path):
        p = self._payload()
        p["schema"] = "something.else"
        with pytest.raises(TrajectoryFormatError, match="something.else"):
            load_trajectory(_save_raw(p, tmp_path / "t.pt"))

    def test_error_names_the_file(self, tmp_path):
        p = self._payload()
        p["mode"] = "bogus"
        path = _save_raw(p, tmp_path / "named.pt")
        with pytest.raises(TrajectoryFormatError, match="named.pt: mode is"):
            load_trajectory(path)

    def test_missing_steps(self, tmp_path):
        p = self._payload()
        del p["steps"]
        with pytest.raises(TrajectoryFormatError, match="no steps"):
            load_trajectory(_save_raw(p, tmp_path / "t.pt"))

    def test_steps_not_a_dict(self, tmp_path):
        p = self._payload()
        p["steps"] = [1, 2]
        with pytest.raises(TrajectoryFormatError, match="dict of tensors"):
            load_trajectory(_save_raw(p, tmp_path / "t.pt"))

    def test_missing_step_column(self, tmp_path):
        p = self._payload()
        del p["steps"]["margin"]
        with pytest.raises(TrajectoryFormatError, match="missing keys: margin"):
            load_trajectory(_save_raw(p, tmp_path / "t.pt"))

    def test_unknown_step_column(self, tmp_path):
        p = self._payload()
        p["steps"]["full_logits"] = torch.zeros(5, 11)
        with pytest.raises(TrajectoryFormatError, match="unknown keys: full_logits"):
            load_trajectory(_save_raw(p, tmp_path / "t.pt"))

    def test_unknown_header_key(self, tmp_path):
        p = self._payload()
        p["reference"] = "x"
        with pytest.raises(TrajectoryFormatError, match="unknown keys: reference"):
            load_trajectory(_save_raw(p, tmp_path / "t.pt"))

    def test_ragged_columns(self, tmp_path):
        p = self._payload()
        p["steps"]["margin"] = p["steps"]["margin"][:-1]
        with pytest.raises(TrajectoryFormatError, match="steps.margin has shape"):
            load_trajectory(_save_raw(p, tmp_path / "t.pt"))

    def test_top_k_disagrees_with_columns(self, tmp_path):
        p = self._payload()
        p["top_k"] = 3
        with pytest.raises(TrajectoryFormatError, match="header top_k is 3"):
            load_trajectory(_save_raw(p, tmp_path / "t.pt"))

    def test_not_a_dict(self, tmp_path):
        path = _save_raw([1, 2, 3], tmp_path / "t.pt")
        with pytest.raises(TrajectoryFormatError, match="not a dict"):
            load_trajectory(path)

    def test_dict_without_schema_that_is_not_a_split_record(self, tmp_path):
        path = _save_raw({"foo": 1}, tmp_path / "t.pt")
        with pytest.raises(TrajectoryFormatError, match="no 'schema' key"):
            load_trajectory(path)

    def test_garbage_bytes(self, tmp_path):
        path = tmp_path / "t.pt"
        path.write_bytes(b"not a torch file")
        with pytest.raises(TrajectoryFormatError, match="not a readable"):
            load_trajectory(path)

    def test_truncated_file(self, tmp_path):
        rec, _ = _record()
        path = tmp_path / "t.pt"
        rec.save(path)
        path.write_bytes(path.read_bytes()[:200])
        with pytest.raises(TrajectoryFormatError, match="not a readable"):
            load_trajectory(path)

    def test_pickled_object_refused(self, tmp_path):
        p = self._payload()
        p["env"] = _NotATensor()
        path = tmp_path / "t.pt"
        torch.save(p, path)
        with pytest.raises(TrajectoryFormatError, match="not a readable"):
            load_trajectory(path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_trajectory(tmp_path / "absent.pt")

    def test_trajectory_error_is_a_value_error(self):
        assert issubclass(TrajectoryFormatError, ValueError)


# ── File naming ──────────────────────────────────────────────────────────────


class TestRelativePath:
    def test_layout(self):
        rec, _ = _record(device="h100", model_id="qwen3-8b")
        assert rec.relative_path() == Path(
            "h100/qwen3-8b/bfloat16/gsm8k-0042/forced_cached.pt"
        )

    def test_slash_in_model_id(self):
        rec, _ = _record(model_id="Qwen/Qwen3-8B")
        assert rec.relative_path().parts[1] == "Qwen--Qwen3-8B"

    @pytest.mark.parametrize("field", ["model_id", "prompt_id"])
    def test_requires_identity(self, field):
        rec, _ = _record(**{field: None})
        with pytest.raises(ValueError, match=field):
            rec.relative_path()

    def test_dot_component_refused(self):
        rec, _ = _record(prompt_id="..")
        with pytest.raises(ValueError, match="path component"):
            rec.relative_path()

    def test_distinct_runs_get_distinct_paths(self):
        paths = set()
        for m in TRAJECTORY_MODES:
            for d in ("float32", "bfloat16"):
                rec, _ = _record(mode=m)
                rec.header["dtype"] = d
                paths.add(rec.relative_path())
        assert len(paths) == 2 * len(TRAJECTORY_MODES)


# ── Conversion from a v1 SplitTraceRecord ────────────────────────────────────


class _Out:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 37, dim: int = 16, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, vocab)

    def forward(self, input_ids: torch.Tensor) -> _Out:
        return _Out(self.proj(self.emb(input_ids)))


def _tracer(model: nn.Module) -> MultiStepTracer:
    cpu = torch.device("cpu")
    return MultiStepTracer(
        model=model,
        device_a=cpu,
        device_b=cpu,
        backend_a="cuda",
        backend_b="rocm",
        dtype="float32",
        is_lm=True,
    )


class TestFromSplitRecord:
    def _record_half(self, steps=8, autoregressive=True):
        torch.manual_seed(1)
        prompt = torch.randint(0, 37, (1, 5))
        return _tracer(_TinyLM()).record(
            prompt, steps=steps, autoregressive=autoregressive
        )

    def test_argmax_is_token_the_old_code_appended(self):
        rec = self._record_half()
        traj = TrajectoryRecord.from_split_record(rec)
        for i in range(rec.steps - 1):
            assert int(traj.steps.argmax_token[i]) == int(
                rec.token_inputs[i + 1][0, -1]
            )
        assert int(traj.steps.argmax_token[-1]) == int(rec.outputs[-1].argmax())

    def test_fed_tokens(self):
        rec = self._record_half()
        traj = TrajectoryRecord.from_split_record(rec)
        assert int(traj.steps.fed_token[0]) == NO_TOKEN_FED
        for i in range(1, rec.steps):
            assert int(traj.steps.fed_token[i]) == int(rec.token_inputs[i][0, -1])

    def test_header(self):
        rec = self._record_half()
        traj = TrajectoryRecord.from_split_record(rec, top_k=5)
        h = traj.header
        assert h["mode"] == "recompute"
        assert h["token_source"] == SELF_ARGMAX
        assert h["logits_hash_dtype"] == CONVERTED_HASH_DTYPE
        assert h["device"] == "cuda"
        assert h["dtype"] == "float32"
        assert h["top_k"] == 5
        assert h["model_fingerprint"] == rec.env["model_fingerprint"]
        assert h["env"] == rec.env
        for key in ("model_id", "model_revision", "prompt_id", "prompt_sha256",
                    "chat_template_sha256"):  # fmt: skip
            assert h[key] is None

    def test_summaries_from_stored_float32_outputs(self):
        rec = self._record_half()
        traj = TrajectoryRecord.from_split_record(rec, top_k=37)
        for i, out in enumerate(rec.outputs):
            assert bytes(traj.steps.logits_sha256[i].tolist()) == logits_sha256(out[0])
            assert traj.steps.topk_logits.dtype == torch.float32
            assert torch.equal(traj.steps.topk_logits[i], out[0].topk(37).values)

    def test_replay_half_token_source_and_own_argmax(self):
        model = _TinyLM()
        rec = self._record_half()
        replay = _tracer(model).replay(rec)
        seen = {int(t[0, -1]) for t in rec.token_inputs}
        other = next(v for v in range(37) if v not in seen)
        with torch.no_grad():
            replay.outputs[2][0, :] = 0.0
            replay.outputs[2][0, other] = 99.0  # replay picks its own token here
        traj = TrajectoryRecord.from_split_record(replay)
        fed = [int(t[0, -1]) for t in rec.token_inputs[1:]]
        assert traj.header["token_source"] == reference_token_source(fed)
        assert int(traj.steps.argmax_token[2]) == other
        assert int(traj.steps.fed_token[3]) == int(rec.token_inputs[3][0, -1])

    def test_not_autoregressive(self):
        rec = self._record_half(autoregressive=False)
        traj = TrajectoryRecord.from_split_record(rec)
        assert torch.all(traj.steps.fed_token == NO_TOKEN_FED)
        for i, out in enumerate(rec.outputs):
            assert int(traj.steps.argmax_token[i]) == int(out.argmax())

    def test_load_trajectory_converts_old_file_and_compare_unchanged(self, tmp_path):
        rec = self._record_half()
        model = _TinyLM()
        replay = _tracer(model).replay(rec)
        before = compare_records(rec, replay).to_dict()
        rec.save(str(tmp_path / "rec.pt"))
        replay.save(str(tmp_path / "rep.pt"))
        original = (tmp_path / "rec.pt").read_bytes()

        traj = load_trajectory(tmp_path / "rec.pt")
        assert traj.header["mode"] == "recompute"
        assert traj.num_steps == rec.steps
        assert (tmp_path / "rec.pt").read_bytes() == original

        after = compare_records(
            SplitTraceRecord.load(str(tmp_path / "rec.pt")),
            SplitTraceRecord.load(str(tmp_path / "rep.pt")),
        ).to_dict()
        assert after == before

    def test_converted_record_round_trips(self, tmp_path):
        traj = TrajectoryRecord.from_split_record(self._record_half())
        traj.save(tmp_path / "c.pt")
        _assert_records_identical(traj, load_trajectory(tmp_path / "c.pt"))

    def test_newer_split_record_version_rejected(self, tmp_path):
        rec = self._record_half()
        rec.format_version = 99
        rec.save(str(tmp_path / "r.pt"))
        with pytest.raises(TrajectoryFormatError, match="upgrade"):
            load_trajectory(tmp_path / "r.pt")

    def test_empty_split_record(self):
        rec = SplitTraceRecord(
            backend="cpu", dtype="float32", autoregressive=True, is_lm=True
        )
        traj = TrajectoryRecord.from_split_record(rec, top_k=8)
        assert traj.num_steps == 0
        traj.validate()

    def test_non_lm_refused(self):
        rec = SplitTraceRecord(
            backend="cpu", dtype="float32", autoregressive=False, is_lm=False,
            token_inputs=[torch.zeros(1, 4)], outputs=[torch.zeros(1, 4)],
        )  # fmt: skip
        with pytest.raises(ValueError, match="language-model"):
            TrajectoryRecord.from_split_record(rec)

    def test_batch_refused(self):
        rec = SplitTraceRecord(
            backend="cpu", dtype="float32", autoregressive=False, is_lm=True,
            token_inputs=[torch.zeros(2, 4, dtype=torch.long)],
            outputs=[torch.zeros(2, 6)],
        )  # fmt: skip
        with pytest.raises(ValueError, match=r"\[1, seq\]"):
            TrajectoryRecord.from_split_record(rec)

    def test_mismatched_lengths_refused(self):
        rec = SplitTraceRecord(
            backend="cpu", dtype="float32", autoregressive=False, is_lm=True,
            token_inputs=[], outputs=[torch.zeros(1, 6)],
        )  # fmt: skip
        with pytest.raises(ValueError, match="outputs"):
            TrajectoryRecord.from_split_record(rec)


def test_exported_from_torchbridge_testing():
    for name in (
        "TrajectoryRecord",
        "TrajectorySteps",
        "TrajectoryFormatError",
        "load_trajectory",
        "make_header",
        "TRAJECTORY_SCHEMA",
        "TRAJECTORY_SCHEMA_VERSION",
    ):
        assert name in tb_testing.__all__
        assert getattr(tb_testing, name) is not None
    assert tb_testing.TrajectoryRecord is TrajectoryRecord
