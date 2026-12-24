"""
Unit tests for torchbridge.testing.prompt_suite.

Covers:
  - Canonical hashing: stable, key-order independent, pinned golden values
  - The committed core-v1 manifest: loads, verifies, pinned suite hash, licences
  - Tamper detection: edited text, edited hash, added/removed/duplicated
    prompts, edited header, unknown keys, newer schema
  - Building a suite and round-tripping it through JSONL
  - Verification against the source dataset (with an injected fetcher)
  - Chat-template rendering with a stub tokenizer (no download)
  - Pinned model revision: validation, resolution, passed to the tokenizer
  - Package-level export and packaging of the manifest
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

from torchbridge.testing import prompt_suite as ps
from torchbridge.testing.prompt_suite import (
    PromptEntry,
    PromptIntegrityError,
    PromptSource,
    PromptSuite,
    PromptSuiteError,
    available_suites,
    canonical_json,
    chat_template_sha256,
    input_ids_sha256,
    load_tokenizer,
    messages_sha256,
    resolve_model_revision,
    suite_sha256,
    validate_revision,
)

CORE_V1_SHA256 = "7fb625befb180e3f6428c92c9b68b9bf79cef1324f038a4a61173114a4a6e51b"
"""Pinned hash of the committed core-v1 suite.

If this test fails, core-v1 was changed. A published suite version must never
change: add core-v2 instead, so results measured on core-v1 stay comparable.
"""

REV_A = "a" * 40
REV_B = "b" * 40
SHA_RE = re.compile(r"^[0-9a-f]{64}$")

MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "torchbridge"
    / "testing"
    / "prompt_suites"
    / "core-v1.jsonl"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class StubTokenizer:
    """Minimal stand-in for a HuggingFace tokenizer: one token per character.

    ``chat_template`` is a format string applied to each message; the stub
    honours ``add_generation_prompt`` and an ``enable_thinking`` template kwarg
    so tests can see both reach the template.
    """

    def __init__(self, chat_template: str | None = "<|{role}|>{content}\n"):
        self.chat_template = chat_template
        self.calls: list[dict] = []

    def apply_chat_template(
        self,
        messages,
        add_generation_prompt=False,
        tokenize=True,
        chat_template=None,
        **kwargs,
    ):
        self.calls.append(
            {
                "add_generation_prompt": add_generation_prompt,
                "tokenize": tokenize,
                "kwargs": kwargs,
            }
        )
        assert tokenize is False
        tpl = chat_template or self.chat_template
        text = "".join(tpl.format(**m) for m in messages)
        if add_generation_prompt:
            text += "<|assistant|>"
            if kwargs.get("enable_thinking") is False:
                text += "<think></think>"
        return text

    def __call__(self, text, add_special_tokens=True):
        ids = [ord(c) for c in text]
        if add_special_tokens:
            ids = [0] + ids
        return {"input_ids": ids}


def _rows():
    return {
        "gsm8k": {"question": "What is 2 + 3?", "answer": "5"},
        "chat": {"prompt": ["Write a haiku about rain.", "Now about snow."]},
    }


def _small_suite(name: str = "unit-v1") -> PromptSuite:
    rows = _rows()
    sources = [
        PromptSource("example/gsm", REV_A, "MIT", "https://example.invalid/gsm"),
        PromptSource("example/chat", REV_B, "Apache-2.0", "https://example.invalid/c"),
    ]
    entries = [
        PromptEntry.from_row(
            prompt_id="gsm-0000",
            task="gsm8k",
            source="example/gsm",
            source_config="main",
            source_split="test",
            source_revision=REV_A,
            row=0,
            builder="gsm8k-question-v1",
            dataset_row=rows["gsm8k"],
        ),
        PromptEntry.from_row(
            prompt_id="chat-0000",
            task="chat",
            source="example/chat",
            source_config="default",
            source_split="train",
            source_revision=REV_B,
            row=0,
            builder="mt-bench-first-turn-v1",
            dataset_row=rows["chat"],
        ),
    ]
    return PromptSuite.build(name, "unit test suite", sources, entries)


def _lines(suite: PromptSuite | None = None) -> list[dict]:
    text = suite.to_jsonl() if suite else MANIFEST.read_text(encoding="utf-8")
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def _dump(records: list[dict]) -> str:
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"


def _rehash_prompt(record: dict) -> None:
    record["messages_sha256"] = messages_sha256(record["messages"])


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


class TestHashing:
    def test_canonical_json_ignores_key_order(self):
        assert canonical_json({"b": 1, "a": [1, 2]}) == canonical_json(
            {"a": [1, 2], "b": 1}
        )

    def test_canonical_json_keeps_unicode_as_utf8(self):
        assert canonical_json({"t": "Janet’s"}) == '{"t":"Janet’s"}'.encode()

    def test_canonical_json_refuses_nan(self):
        with pytest.raises(ValueError):
            canonical_json({"x": float("nan")})

    def test_messages_hash_golden_value(self):
        # Pinned so a change to canonicalisation cannot pass unnoticed: every
        # committed messages_sha256 would silently stop matching.
        msgs = [{"role": "user", "content": "What is 2 + 3?"}]
        expected = ps.hashlib.sha256(
            b'[{"content":"What is 2 + 3?","role":"user"}]'
        ).hexdigest()
        assert messages_sha256(msgs) == expected

    def test_messages_hash_is_stable_across_calls_and_key_order(self):
        a = [{"role": "user", "content": "hi"}]
        b = [{"content": "hi", "role": "user"}]
        assert messages_sha256(a) == messages_sha256(a) == messages_sha256(b)

    def test_one_character_changes_messages_hash(self):
        a = [{"role": "user", "content": "What is 2 + 3?"}]
        b = [{"role": "user", "content": "What is 2 + 4?"}]
        assert messages_sha256(a) != messages_sha256(b)

    def test_role_changes_messages_hash(self):
        a = [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]
        b = [{"role": "user", "content": "x"}, {"role": "user", "content": "y"}]
        assert messages_sha256(a) != messages_sha256(b)

    def test_input_ids_hash_golden_value(self):
        expected = ps.hashlib.sha256(
            (1).to_bytes(8, "little") + (151643).to_bytes(8, "little")
        ).hexdigest()
        assert input_ids_sha256([1, 151643]) == expected

    def test_input_ids_hash_list_and_tensor_agree(self):
        ids = [5, 6, 7]
        assert input_ids_sha256(ids) == input_ids_sha256(torch.tensor([ids]))
        assert input_ids_sha256(ids) == input_ids_sha256(
            torch.tensor(ids, dtype=torch.int32)
        )

    def test_input_ids_hash_is_order_sensitive(self):
        assert input_ids_sha256([1, 2]) != input_ids_sha256([2, 1])

    @pytest.mark.parametrize("bad", [[1.0, 2.0], [True, 2], ["1"]])
    def test_input_ids_hash_rejects_non_integers(self, bad):
        with pytest.raises(PromptSuiteError):
            input_ids_sha256(bad)

    def test_chat_template_hash_string_and_mapping(self):
        assert chat_template_sha256("abc") == ps.hashlib.sha256(b"abc").hexdigest()
        assert chat_template_sha256({"a": "1", "b": "2"}) == chat_template_sha256(
            {"b": "2", "a": "1"}
        )
        assert chat_template_sha256("abc") != chat_template_sha256("abd")

    def test_chat_template_hash_rejects_other_types(self):
        with pytest.raises(PromptSuiteError):
            chat_template_sha256(42)  # type: ignore[arg-type]


class TestMessageValidation:
    @pytest.mark.parametrize(
        "msgs",
        [
            [],
            "hello",
            [{"role": "user"}],
            [{"role": "user", "content": "x", "name": "n"}],
            [{"role": "tool", "content": "x"}],
            [{"role": "user", "content": ""}],
            [{"role": "user", "content": 3}],
            [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        ],
    )
    def test_invalid_messages_rejected(self, msgs):
        with pytest.raises(PromptSuiteError):
            messages_sha256(msgs)


# ---------------------------------------------------------------------------
# The committed suite
# ---------------------------------------------------------------------------


class TestCoreV1:
    def test_loads_by_name(self):
        suite = PromptSuite.load("core-v1")
        assert suite.name == "core-v1"
        assert len(suite) == 16

    def test_suite_hash_is_pinned(self):
        assert PromptSuite.load("core-v1").suite_sha256 == CORE_V1_SHA256

    def test_four_task_types_four_prompts_each(self):
        groups = PromptSuite.load("core-v1").by_task()
        assert set(groups) == {"gsm8k", "humaneval", "function_calling", "chat"}
        assert all(len(v) == 4 for v in groups.values())

    def test_every_source_has_licence_and_pinned_revision(self):
        suite = PromptSuite.load("core-v1")
        licences = {s.source: s.license for s in suite.sources}
        assert licences == {
            "openai/gsm8k": "MIT",
            "openai/openai_humaneval": "MIT",
            "NousResearch/hermes-function-calling-v1": "Apache-2.0",
            "HuggingFaceH4/mt_bench_prompts": "Apache-2.0",
        }
        for s in suite.sources:
            assert re.fullmatch(r"[0-9a-f]{40}", s.revision)
            assert s.revision in s.url

    def test_every_prompt_hash_matches_its_text(self):
        for p in PromptSuite.load("core-v1"):
            assert messages_sha256(p.messages_list()) == p.messages_sha256

    def test_prompt_ids_unique_and_rows_match_ids(self):
        suite = PromptSuite.load("core-v1")
        ids = [p.prompt_id for p in suite]
        assert len(set(ids)) == len(ids)
        for p in suite:
            assert p.prompt_id.endswith(f"-{p.row:04d}")

    def test_function_calling_prompts_drop_the_reference_answer(self):
        for p in PromptSuite.load("core-v1").by_task()["function_calling"]:
            assert [m["role"] for m in p.messages] == ["system", "user"]
            assert "<tools>" in p.messages[0]["content"]

    def test_load_by_path_matches_load_by_name(self):
        assert (
            PromptSuite.load(MANIFEST).suite_sha256
            == PromptSuite.load(str(MANIFEST)).suite_sha256
            == CORE_V1_SHA256
        )

    def test_available_suites_lists_core(self):
        assert "core-v1" in available_suites()

    def test_round_trip_reproduces_file(self):
        suite = PromptSuite.load("core-v1")
        assert suite.to_jsonl() == MANIFEST.read_text(encoding="utf-8")

    def test_get_and_missing(self):
        suite = PromptSuite.load("core-v1")
        assert suite.get("gsm8k-test-0000").task == "gsm8k"
        with pytest.raises(KeyError):
            suite.get("nope")


# ---------------------------------------------------------------------------
# Tamper detection
# ---------------------------------------------------------------------------


class TestTamperDetection:
    def test_edited_prompt_text_raises(self):
        recs = _lines()
        recs[1]["messages"][0]["content"] = recs[1]["messages"][0]["content"].replace(
            "16", "17", 1
        )
        with pytest.raises(PromptIntegrityError, match="gsm8k-test-0000"):
            PromptSuite.from_jsonl(_dump(recs))

    def test_edited_text_with_recomputed_prompt_hash_caught_by_suite_hash(self):
        recs = _lines()
        recs[1]["messages"][0]["content"] += " "
        _rehash_prompt(recs[1])
        with pytest.raises(PromptIntegrityError, match="suite_sha256"):
            PromptSuite.from_jsonl(_dump(recs))

    def test_edited_prompt_hash_raises(self):
        recs = _lines()
        recs[2]["messages_sha256"] = "0" * 64
        with pytest.raises(PromptIntegrityError):
            PromptSuite.from_jsonl(_dump(recs))

    def test_removed_prompt_raises(self):
        recs = _lines()
        del recs[5]
        with pytest.raises(PromptIntegrityError, match="suite_sha256"):
            PromptSuite.from_jsonl(_dump(recs))

    def test_added_prompt_raises(self):
        recs = _lines()
        extra = dict(recs[1], prompt_id="gsm8k-test-9999", row=9999)
        recs.append(extra)
        with pytest.raises(PromptIntegrityError, match="suite_sha256"):
            PromptSuite.from_jsonl(_dump(recs))

    def test_duplicated_prompt_raises(self):
        recs = _lines()
        recs.append(recs[1])
        with pytest.raises(PromptSuiteError, match="duplicate"):
            PromptSuite.from_jsonl(_dump(recs))

    @pytest.mark.parametrize(
        "field,value",
        [
            ("row", 7),
            ("source_split", "train"),
            ("task", "other"),
            ("source_config", "socratic"),
        ],
    )
    def test_edited_prompt_metadata_raises(self, field, value):
        recs = _lines()
        recs[1][field] = value
        with pytest.raises(PromptIntegrityError):
            PromptSuite.from_jsonl(_dump(recs))

    def test_edited_licence_raises(self):
        recs = _lines()
        recs[0]["sources"][0]["license"] = "proprietary"
        with pytest.raises(PromptIntegrityError):
            PromptSuite.from_jsonl(_dump(recs))

    def test_edited_description_raises(self):
        recs = _lines()
        recs[0]["description"] += "!"
        with pytest.raises(PromptIntegrityError):
            PromptSuite.from_jsonl(_dump(recs))

    def test_edited_suite_hash_raises(self):
        recs = _lines()
        recs[0]["suite_sha256"] = "f" * 64
        with pytest.raises(PromptIntegrityError):
            PromptSuite.from_jsonl(_dump(recs))

    def test_reordered_prompts_load_with_same_hash(self):
        recs = _lines()
        reordered = [recs[0]] + list(reversed(recs[1:]))
        suite = PromptSuite.from_jsonl(_dump(reordered))
        assert suite.suite_sha256 == CORE_V1_SHA256

    def test_unknown_prompt_key_rejected(self):
        recs = _lines()
        recs[1]["split"] = "heldout"
        with pytest.raises(PromptSuiteError, match="unknown keys"):
            PromptSuite.from_jsonl(_dump(recs))

    def test_unknown_header_key_rejected(self):
        recs = _lines()
        recs[0]["salt"] = "x"
        with pytest.raises(PromptSuiteError, match="unknown keys"):
            PromptSuite.from_jsonl(_dump(recs))

    def test_newer_schema_version_rejected(self):
        recs = _lines()
        recs[0]["schema_version"] = ps.PROMPT_SUITE_SCHEMA_VERSION + 1
        with pytest.raises(PromptSuiteError, match="newer"):
            PromptSuite.from_jsonl(_dump(recs))

    @pytest.mark.parametrize("version", [0, "1", True, None])
    def test_invalid_schema_version_rejected(self, version):
        recs = _lines()
        recs[0]["schema_version"] = version
        with pytest.raises(PromptSuiteError):
            PromptSuite.from_jsonl(_dump(recs))

    def test_wrong_schema_rejected(self):
        recs = _lines()
        recs[0]["schema"] = "something.else"
        with pytest.raises(PromptSuiteError, match="not a prompt suite"):
            PromptSuite.from_jsonl(_dump(recs))

    def test_header_must_come_first(self):
        recs = _lines()
        with pytest.raises(PromptSuiteError, match="header"):
            PromptSuite.from_jsonl(_dump(recs[1:] + recs[:1]))

    def test_empty_and_non_json_rejected(self):
        with pytest.raises(PromptSuiteError, match="empty"):
            PromptSuite.from_jsonl("\n\n")
        with pytest.raises(PromptSuiteError, match="JSONL"):
            PromptSuite.from_jsonl("{not json}\n")

    def test_header_only_rejected(self):
        with pytest.raises(PromptSuiteError, match="no prompts"):
            PromptSuite.from_jsonl(_dump(_lines()[:1]))

    def test_short_source_revision_rejected(self):
        recs = _lines()
        recs[0]["sources"][0]["revision"] = "main"
        with pytest.raises(PromptSuiteError, match="full commit hash"):
            PromptSuite.from_jsonl(_dump(recs))

    def test_prompt_revision_mismatch_with_header_rejected(self):
        recs = _lines()
        recs[1]["source_revision"] = REV_A
        with pytest.raises(PromptSuiteError, match="header pins"):
            PromptSuite.from_jsonl(_dump(recs))

    def test_prompt_from_unlisted_source_rejected(self):
        recs = _lines()
        recs[1]["source"] = "someone/else"
        with pytest.raises(PromptSuiteError, match="does not list"):
            PromptSuite.from_jsonl(_dump(recs))

    def test_unknown_builder_rejected(self):
        recs = _lines()
        recs[1]["builder"] = "made-up-v9"
        with pytest.raises(PromptSuiteError, match="builder"):
            PromptSuite.from_jsonl(_dump(recs))

    def test_tampered_file_on_disk_raises(self, tmp_path):
        text = MANIFEST.read_text(encoding="utf-8").replace("Janet", "Jane", 1)
        path = tmp_path / "core-v1.jsonl"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(PromptIntegrityError):
            PromptSuite.load(path)


class TestNames:
    @pytest.mark.parametrize("name", ["../core-v1", "core", "Core-V1", "core-v1/x"])
    def test_invalid_names_rejected(self, name):
        with pytest.raises(PromptSuiteError, match="invalid suite name"):
            PromptSuite.load(name)

    def test_unknown_name_lists_available(self):
        with pytest.raises(PromptSuiteError, match="core-v1"):
            PromptSuite.load("missing-v1")

    def test_declared_name_must_match_requested(self):
        with pytest.raises(PromptSuiteError, match="loaded as"):
            PromptSuite.from_jsonl(
                MANIFEST.read_text(encoding="utf-8"), expected_name="core-v2"
            )

    def test_missing_path_raises(self, tmp_path):
        with pytest.raises(PromptSuiteError, match="cannot read"):
            PromptSuite.load(tmp_path / "absent.jsonl")


# ---------------------------------------------------------------------------
# Building and source verification
# ---------------------------------------------------------------------------


class TestBuildAndSource:
    def test_build_round_trip(self, tmp_path):
        suite = _small_suite()
        path = suite.save(tmp_path / "unit-v1.jsonl")
        loaded = PromptSuite.load(path)
        assert loaded.suite_sha256 == suite.suite_sha256
        assert loaded.prompts == suite.prompts
        assert SHA_RE.match(suite.suite_sha256)

    def test_suite_hash_function_matches(self):
        suite = _small_suite()
        recs = _lines(suite)
        assert suite_sha256(recs[0], recs[1:]) == suite.suite_sha256

    def test_build_rejects_revision_mismatch(self):
        suite = _small_suite()
        bad = PromptEntry(**{**suite.prompts[0].__dict__, "source_revision": REV_B})
        with pytest.raises(PromptSuiteError, match="header pins"):
            PromptSuite.build("unit-v1", "d", suite.sources, [bad])

    def test_build_rejects_duplicate_source(self):
        suite = _small_suite()
        with pytest.raises(PromptSuiteError, match="more than once"):
            PromptSuite.build(
                "unit-v1", "d", suite.sources + suite.sources[:1], suite.prompts
            )

    def test_from_row_unknown_builder(self):
        with pytest.raises(PromptSuiteError, match="unknown builder"):
            PromptEntry.from_row(
                prompt_id="x",
                task="t",
                source="s",
                source_config="c",
                source_split="test",
                source_revision=REV_A,
                row=0,
                builder="nope",
                dataset_row={},
            )

    def test_builders(self):
        b = ps.BUILDERS
        assert b["gsm8k-question-v1"]({"question": "Q?"}) == [
            {"role": "user", "content": "Q?"}
        ]
        he = b["humaneval-complete-v1"]({"prompt": "def f():\n    pass\n"})
        assert he[0]["content"].endswith("```python\ndef f():\n    pass\n```")
        fc = b["hermes-fc-singleturn-v1"](
            {
                "conversations": [
                    {"from": "system", "value": "tools"},
                    {"from": "human", "value": "call it"},
                    {"from": "gpt", "value": "<tool_call>answer</tool_call>"},
                ]
            }
        )
        assert fc == [
            {"role": "system", "content": "tools"},
            {"role": "user", "content": "call it"},
        ]
        assert b["mt-bench-first-turn-v1"]({"prompt": ["one", "two"]}) == [
            {"role": "user", "content": "one"}
        ]

    def test_verify_against_source_passes_on_matching_rows(self):
        suite = _small_suite()
        rows = _rows()
        suite.verify_against_source(
            lambda e: rows["gsm8k"] if e.task == "gsm8k" else rows["chat"]
        )

    def test_verify_against_source_raises_on_changed_upstream_text(self):
        suite = _small_suite()
        rows = _rows()
        changed = {"question": "What is 2 + 4?", "answer": "6"}
        with pytest.raises(PromptIntegrityError, match="gsm-0000"):
            suite.verify_against_source(
                lambda e: changed if e.task == "gsm8k" else rows["chat"]
            )

    def test_default_fetcher_uses_pinned_revision(self):
        calls = []

        def fake_load_dataset(source, config, split, revision):
            calls.append((source, config, split, revision))
            return [{"question": "What is 2 + 3?"}]

        fake = mock.MagicMock(load_dataset=fake_load_dataset)
        with mock.patch.dict(sys.modules, {"datasets": fake}):
            entry = _small_suite().get("gsm-0000")
            row = ps.fetch_dataset_row(entry)
        assert row == {"question": "What is 2 + 3?"}
        assert calls == [("example/gsm", "main", "test", REV_A)]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


class TestRender:
    def test_render_is_deterministic(self):
        suite = PromptSuite.load("core-v1")
        a = [p.input_ids_sha256 for p in suite.render(StubTokenizer())]
        b = [p.input_ids_sha256 for p in suite.render(StubTokenizer())]
        assert a == b
        assert len(a) == 16
        assert len(set(a)) == 16

    def test_render_output_shape_and_hash(self):
        p = next(_small_suite().render(StubTokenizer()))
        assert p.input_ids.dtype == torch.long
        assert p.input_ids.shape[0] == 1
        assert p.input_ids_sha256 == input_ids_sha256(p.input_ids)
        text = "".join(chr(i) for i in p.input_ids[0].tolist())
        assert text == "<|user|>What is 2 + 3?\n<|assistant|>"

    def test_generation_prompt_and_no_extra_special_tokens(self):
        tok = StubTokenizer()
        p = next(_small_suite().render(tok))
        assert tok.calls[0]["add_generation_prompt"] is True
        assert p.input_ids[0, 0].item() != 0  # stub's BOS not added twice

    def test_one_character_in_message_changes_input_hash(self):
        suite = _small_suite()
        rows = _rows()
        rows["gsm8k"] = {"question": "What is 2 + 4?"}
        other = PromptSuite.build(
            "unit-v1",
            "unit test suite",
            suite.sources,
            [
                PromptEntry.from_row(
                    **{
                        k: getattr(suite.prompts[0], k)
                        for k in (
                            "prompt_id",
                            "task",
                            "source",
                            "source_config",
                            "source_split",
                            "source_revision",
                            "row",
                            "builder",
                        )
                    },
                    dataset_row=rows["gsm8k"],
                )
            ],
        )
        a = next(suite.render(StubTokenizer())).input_ids_sha256
        b = next(other.render(StubTokenizer())).input_ids_sha256
        assert a != b

    def test_template_change_changes_both_hashes(self):
        suite = _small_suite()
        a = next(suite.render(StubTokenizer("<|{role}|>{content}\n")))
        b = next(suite.render(StubTokenizer("<|{role}|> {content}\n")))
        assert a.chat_template_sha256 != b.chat_template_sha256
        assert a.input_ids_sha256 != b.input_ids_sha256
        assert a.messages_sha256 == b.messages_sha256

    def test_template_kwargs_recorded_and_applied(self):
        suite = _small_suite()
        tok = StubTokenizer()
        on = next(suite.render(tok, template_kwargs={"enable_thinking": False}))
        off = next(suite.render(tok))
        assert on.template_kwargs == {"enable_thinking": False}
        assert off.template_kwargs == {}
        assert tok.calls[0]["kwargs"] == {"enable_thinking": False}
        assert on.input_ids_sha256 != off.input_ids_sha256

    def test_template_kwargs_are_copied(self):
        kwargs = {"enable_thinking": False}
        p = next(_small_suite().render(StubTokenizer(), template_kwargs=kwargs))
        kwargs["enable_thinking"] = True
        assert p.template_kwargs == {"enable_thinking": False}

    def test_non_serialisable_template_kwargs_rejected(self):
        with pytest.raises(PromptSuiteError, match="JSON"):
            next(
                _small_suite().render(StubTokenizer(), template_kwargs={"f": object()})
            )

    @pytest.mark.parametrize(
        "key", ["add_generation_prompt", "tokenize", "chat_template"]
    )
    def test_reserved_template_kwargs_rejected(self, key):
        with pytest.raises(PromptSuiteError, match="may not set"):
            next(_small_suite().render(StubTokenizer(), template_kwargs={key: True}))

    def test_tokenizer_without_template_refused(self):
        with pytest.raises(PromptSuiteError, match="no chat template"):
            next(_small_suite().render(StubTokenizer(chat_template=None)))

    def test_explicit_template_overrides_missing_one(self):
        tpl = "[{role}] {content}\n"
        p = next(_small_suite().render(StubTokenizer(None), chat_template=tpl))
        assert p.chat_template_sha256 == chat_template_sha256(tpl)

    def test_model_revision_recorded(self):
        rev = "c1899de289a04d12100db370d81485cdf75e47ca"
        p = next(_small_suite().render(StubTokenizer(), model_revision=rev))
        assert p.model_revision == rev
        assert p.header_fields()["model_revision"] == rev

    def test_model_revision_defaults_to_none(self):
        assert next(_small_suite().render(StubTokenizer())).model_revision is None

    @pytest.mark.parametrize("rev", ["main", "c1899de", "C" * 40, ""])
    def test_unpinned_model_revision_rejected(self, rev):
        with pytest.raises(PromptSuiteError, match="commit hash"):
            next(_small_suite().render(StubTokenizer(), model_revision=rev))

    def test_header_fields(self):
        suite = _small_suite()
        p = next(suite.render(StubTokenizer(), model_revision=REV_A))
        h = p.header_fields()
        assert h == {
            "prompt_id": "gsm-0000",
            "prompt_sha256": suite.prompts[0].messages_sha256,
            "prompt_suite": "unit-v1",
            "prompt_suite_sha256": suite.suite_sha256,
            "chat_template_sha256": p.chat_template_sha256,
            "template_kwargs": {},
            "model_revision": REV_A,
            "input_ids_sha256": p.input_ids_sha256,
            "seq_len": p.input_ids.shape[-1],
        }
        json.dumps(h)

    def test_empty_render_rejected(self):
        tok = StubTokenizer()
        tok.apply_chat_template = lambda *a, **k: ""  # type: ignore[method-assign]
        with pytest.raises(PromptSuiteError, match="no text"):
            next(_small_suite().render(tok))


# ---------------------------------------------------------------------------
# Model revision and tokenizer loading
# ---------------------------------------------------------------------------


class TestRevision:
    def test_validate_revision(self):
        assert validate_revision(REV_A) == REV_A
        for bad in ["main", "v1.0", REV_A[:12], REV_A + "a", None]:
            with pytest.raises(PromptSuiteError):
                validate_revision(bad)  # type: ignore[arg-type]

    def test_full_hash_resolves_without_hub(self):
        with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
            assert resolve_model_revision("org/model", REV_B) == REV_B

    def test_branch_resolved_through_hub(self):
        api = mock.MagicMock()
        api.return_value.model_info.return_value.sha = REV_A
        fake = mock.MagicMock(HfApi=api)
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            assert resolve_model_revision("org/model", "main") == REV_A
        api.return_value.model_info.assert_called_once_with(
            "org/model", revision="main"
        )

    def test_hub_returning_non_hash_rejected(self):
        api = mock.MagicMock()
        api.return_value.model_info.return_value.sha = None
        fake = mock.MagicMock(HfApi=api)
        with (
            mock.patch.dict(sys.modules, {"huggingface_hub": fake}),
            pytest.raises(PromptSuiteError),
        ):
            resolve_model_revision("org/model", "main")

    def test_load_tokenizer_passes_revision(self):
        auto = mock.MagicMock()
        fake = mock.MagicMock(AutoTokenizer=auto)
        with mock.patch.dict(sys.modules, {"transformers": fake}):
            load_tokenizer("org/model", REV_A, trust_remote_code=False)
        auto.from_pretrained.assert_called_once_with(
            "org/model", revision=REV_A, trust_remote_code=False
        )

    def test_load_tokenizer_refuses_branch(self):
        auto = mock.MagicMock()
        fake = mock.MagicMock(AutoTokenizer=auto)
        with (
            mock.patch.dict(sys.modules, {"transformers": fake}),
            pytest.raises(PromptSuiteError),
        ):
            load_tokenizer("org/model", "main")
        auto.from_pretrained.assert_not_called()


# ---------------------------------------------------------------------------
# Real tokenizer (only if already cached locally; never downloads)
# ---------------------------------------------------------------------------


QWEN_REV = "c1899de289a04d12100db370d81485cdf75e47ca"


@pytest.fixture(scope="module")
def qwen_tokenizer():
    pytest.importorskip("transformers")
    try:
        return load_tokenizer("Qwen/Qwen3-0.6B", QWEN_REV, local_files_only=True)
    except Exception as exc:  # not cached on this machine
        pytest.skip(f"Qwen3-0.6B tokenizer not cached: {exc}")


class TestRealTokenizer:
    def test_core_v1_renders_reproducibly(self, qwen_tokenizer):
        suite = PromptSuite.load("core-v1")
        a = list(suite.render(qwen_tokenizer, model_revision=QWEN_REV))
        b = list(suite.render(qwen_tokenizer, model_revision=QWEN_REV))
        assert [p.input_ids_sha256 for p in a] == [p.input_ids_sha256 for p in b]
        assert all(p.input_ids.shape[-1] > 10 for p in a)
        assert all(p.model_revision == QWEN_REV for p in a)

    def test_template_kwargs_reach_real_template(self, qwen_tokenizer):
        suite = PromptSuite.load("core-v1")
        on = next(
            suite.render(qwen_tokenizer, template_kwargs={"enable_thinking": True})
        )
        off = next(
            suite.render(qwen_tokenizer, template_kwargs={"enable_thinking": False})
        )
        assert on.input_ids_sha256 != off.input_ids_sha256
        assert on.chat_template_sha256 == off.chat_template_sha256


# ---------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------


class TestPackaging:
    def test_exported_from_testing_package(self):
        import torchbridge.testing as t

        for name in (
            "PromptSuite",
            "PromptEntry",
            "RenderedPrompt",
            "PromptSuiteError",
            "PromptIntegrityError",
        ):
            assert name in t.__all__
            assert getattr(t, name) is getattr(ps, name)

    def test_manifest_declared_as_package_data(self):
        pyproject = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text()
        assert '"torchbridge.testing" = ["prompt_suites/*.jsonl"]' in pyproject
