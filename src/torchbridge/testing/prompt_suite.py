# SPDX-License-Identifier: Apache-2.0
"""
Prompt Suite

A versioned set of real prompts, each pinned to a dataset revision and hashed,
rendered through a model's own chat template at a pinned model revision.

Every language-model trace used to run on one synthetic input: token id ``1``
repeated. Whether a token flips between two devices depends on the top-1/top-2
margin at each step, and that depends on the content. A repeated token is an
unusual, low-entropy context, and one prompt is a sample of one. This module
supplies the alternative: a suite manifest of prompts drawn from public
benchmarks, covering arithmetic reasoning, code, function calling and open
chat.

**Manifest.** ``prompt_suites/<name>.jsonl`` (for example ``core-v1.jsonl``).
The first line is the suite header; every later line is one prompt::

    {"kind": "suite", "schema": "torchbridge.prompt_suite", "schema_version": 1,
     "name": "core-v1", "description": "...", "sources": [...],
     "suite_sha256": "..."}
    {"kind": "prompt", "prompt_id": "gsm8k-test-0000", "task": "gsm8k",
     "source": "openai/gsm8k", "source_config": "main", "source_split": "test",
     "source_revision": "<dataset commit sha>", "row": 0,
     "builder": "gsm8k-question-v1", "messages": [...],
     "messages_sha256": "..."}

The header's ``sources`` list names each dataset, the commit it is pinned to
and its licence. Prompt text is committed only for sources whose licence
allows redistribution; the licence is stated in the header so it travels with
the text.

**Hashes.**

- ``messages_sha256`` — SHA-256 of the canonical JSON (sorted keys, no
  whitespace, UTF-8) of the prompt's ``messages`` list.
- ``suite_sha256`` — SHA-256 of the canonical JSON of the header (without
  ``suite_sha256``) and every prompt record (without ``messages``, which
  ``messages_sha256`` already covers), records sorted by ``prompt_id``. It is
  independent of line order, so reordering the file does not change it, but
  any change to any field of any record does.

:meth:`PromptSuite.load` recomputes both and raises
:class:`PromptIntegrityError` on any mismatch: an edited prompt, an edited
hash, an added or removed prompt, or a changed header. There is no "warn and
continue" path; a suite that does not match its hashes is not the suite.

:meth:`PromptSuite.verify_against_source` goes one step further: it fetches
each row from the pinned dataset revision through the ``datasets`` library,
rebuilds the messages with the recorded builder, and checks the hash. That is
how the committed text is shown to be the published text.

**Rendering.** :meth:`PromptSuite.render` applies
``tokenizer.apply_chat_template(messages, add_generation_prompt=True,
**template_kwargs)`` and records ``chat_template_sha256``, the
``template_kwargs`` used, the ``model_revision`` (a full commit hash) and
``input_ids_sha256`` of the rendered token ids. A tokenizer without a chat
template is refused rather than silently fed raw text.

Usage::

    from torchbridge.testing.prompt_suite import (
        PromptSuite, load_tokenizer, resolve_model_revision,
    )

    revision = resolve_model_revision("Qwen/Qwen3-0.6B", "main")
    tokenizer = load_tokenizer("Qwen/Qwen3-0.6B", revision)
    suite = PromptSuite.load("core-v1")
    for p in suite.render(tokenizer, model_revision=revision):
        p.prompt_id, p.input_ids.shape, p.input_ids_sha256
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROMPT_SUITE_SCHEMA = "torchbridge.prompt_suite"
"""Value of the header's ``schema`` key; distinguishes a suite from other JSONL."""

PROMPT_SUITE_SCHEMA_VERSION = 1
"""Newest manifest schema this reader understands."""

_SUITE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*-v[0-9]+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_ROLES = frozenset({"system", "user", "assistant"})

_HEADER_KEYS = frozenset(
    {
        "kind",
        "schema",
        "schema_version",
        "name",
        "description",
        "sources",
        "suite_sha256",
    }
)
_SOURCE_KEYS = frozenset({"source", "revision", "license", "url"})
_PROMPT_KEYS = frozenset(
    {
        "kind",
        "prompt_id",
        "task",
        "source",
        "source_config",
        "source_split",
        "source_revision",
        "row",
        "builder",
        "messages",
        "messages_sha256",
    }
)


class PromptSuiteError(ValueError):
    """A prompt suite manifest is malformed or cannot be used."""


class PromptIntegrityError(PromptSuiteError):
    """A prompt or suite does not match its recorded hash."""


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def canonical_json(obj: Any) -> bytes:
    """Serialise ``obj`` to the canonical bytes every hash here is taken over.

    Sorted keys, no whitespace, non-ASCII kept as UTF-8, NaN refused. Two
    machines with different Python versions or dict insertion orders produce
    the same bytes for the same data.
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def messages_sha256(messages: Sequence[Mapping[str, str]]) -> str:
    """SHA-256 of the canonical JSON of a chat ``messages`` list."""
    return _sha256(canonical_json(_normalise_messages(messages)))


def input_ids_sha256(input_ids: Sequence[int] | torch.Tensor) -> str:
    """SHA-256 of token ids as little-endian int64, independent of host order.

    Hashing the integers (not a float cast, not a Python repr) keeps the value
    exact for any vocabulary size and identical across platforms.
    """
    if isinstance(input_ids, torch.Tensor):
        ids = input_ids.detach().cpu().reshape(-1).tolist()
    else:
        ids = list(input_ids)
    for i in ids:
        if isinstance(i, bool) or not isinstance(i, int):
            raise PromptSuiteError(f"token ids must be integers, got {i!r}")
    return _sha256(np.asarray(ids, dtype="<i8").tobytes())


def chat_template_sha256(template: str | Mapping[str, str]) -> str:
    """SHA-256 of a chat template.

    A tokenizer may carry one template (a string) or several named ones (a
    dict, e.g. ``{"default": ..., "tool_use": ...}``); the dict form is hashed
    as canonical JSON so key order does not matter.
    """
    if isinstance(template, str):
        return _sha256(template.encode("utf-8"))
    if isinstance(template, Mapping):
        return _sha256(canonical_json(dict(template)))
    raise PromptSuiteError(
        f"chat template must be a string or a mapping, got {type(template).__name__}"
    )


def _normalise_messages(messages: Any) -> list[dict[str, str]]:
    """Validate ``messages`` and return them as plain ``{"role", "content"}`` dicts."""
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        raise PromptSuiteError("messages must be a list of {role, content} objects")
    if not messages:
        raise PromptSuiteError("messages must not be empty")
    out: list[dict[str, str]] = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, Mapping) or set(msg) != {"role", "content"}:
            raise PromptSuiteError(
                f"message {i} must have exactly the keys 'role' and 'content'"
            )
        role, content = msg["role"], msg["content"]
        if role not in _ROLES:
            raise PromptSuiteError(
                f"message {i} has role {role!r}; expected one of {sorted(_ROLES)}"
            )
        if not isinstance(content, str) or not content:
            raise PromptSuiteError(f"message {i} content must be a non-empty string")
        out.append({"role": role, "content": content})
    if out[-1]["role"] != "user":
        raise PromptSuiteError(
            "the last message must be from the user, so the model has a turn to take"
        )
    return out


# ---------------------------------------------------------------------------
# Builders: dataset row -> messages
# ---------------------------------------------------------------------------


def _build_gsm8k_question(row: Mapping[str, Any]) -> list[dict[str, str]]:
    return [{"role": "user", "content": row["question"]}]


def _build_humaneval_complete(row: Mapping[str, Any]) -> list[dict[str, str]]:
    code = row["prompt"].rstrip("\n")
    return [
        {
            "role": "user",
            "content": (
                f"Complete the following Python function.\n\n```python\n{code}\n```"
            ),
        }
    ]


def _build_hermes_singleturn(row: Mapping[str, Any]) -> list[dict[str, str]]:
    # Keep the system prompt (which carries the tool signatures) and the first
    # user turn; drop the reference answer so the model has to produce it.
    roles = {"system": "system", "human": "user"}
    out: list[dict[str, str]] = []
    for turn in row["conversations"]:
        role = roles.get(turn["from"])
        if role is None:
            break
        out.append({"role": role, "content": turn["value"]})
        if role == "user":
            break
    return out


def _build_mt_bench_first_turn(row: Mapping[str, Any]) -> list[dict[str, str]]:
    return [{"role": "user", "content": row["prompt"][0]}]


BUILDERS: dict[str, Callable[[Mapping[str, Any]], list[dict[str, str]]]] = {
    "gsm8k-question-v1": _build_gsm8k_question,
    "humaneval-complete-v1": _build_humaneval_complete,
    "hermes-fc-singleturn-v1": _build_hermes_singleturn,
    "mt-bench-first-turn-v1": _build_mt_bench_first_turn,
}
"""Named, versioned ways of turning a dataset row into chat messages.

A builder's output is part of what ``messages_sha256`` pins, so a builder is
never changed in place: a different construction gets a new name.
"""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptSource:
    """A dataset a suite draws prompts from, pinned to one commit."""

    source: str
    """Dataset id on the HuggingFace Hub, e.g. ``"openai/gsm8k"``."""

    revision: str
    """Full 40-character commit hash of the dataset repository."""

    license: str
    """Licence of the dataset as stated on its card at ``revision``."""

    url: str
    """Where to read the dataset card."""

    def to_dict(self) -> dict[str, str]:
        return {
            "source": self.source,
            "revision": self.revision,
            "license": self.license,
            "url": self.url,
        }


@dataclass(frozen=True)
class PromptEntry:
    """One prompt of a suite: where it came from, its messages and their hash."""

    prompt_id: str
    task: str
    source: str
    source_config: str
    source_split: str
    source_revision: str
    row: int
    builder: str
    messages: tuple[Mapping[str, str], ...]
    messages_sha256: str

    @classmethod
    def from_row(
        cls,
        *,
        prompt_id: str,
        task: str,
        source: str,
        source_config: str,
        source_split: str,
        source_revision: str,
        row: int,
        builder: str,
        dataset_row: Mapping[str, Any],
    ) -> PromptEntry:
        """Build an entry from a dataset row, computing its hash."""
        if builder not in BUILDERS:
            raise PromptSuiteError(f"unknown builder {builder!r}")
        messages = _normalise_messages(BUILDERS[builder](dataset_row))
        return cls(
            prompt_id=prompt_id,
            task=task,
            source=source,
            source_config=source_config,
            source_split=source_split,
            source_revision=source_revision,
            row=row,
            builder=builder,
            messages=tuple(messages),
            messages_sha256=messages_sha256(messages),
        )

    def messages_list(self) -> list[dict[str, str]]:
        """The messages as a fresh list, safe to hand to a tokenizer."""
        return [dict(m) for m in self.messages]

    def to_dict(self, include_messages: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "kind": "prompt",
            "prompt_id": self.prompt_id,
            "task": self.task,
            "source": self.source,
            "source_config": self.source_config,
            "source_split": self.source_split,
            "source_revision": self.source_revision,
            "row": self.row,
            "builder": self.builder,
            "messages_sha256": self.messages_sha256,
        }
        if include_messages:
            d["messages"] = self.messages_list()
        return d


@dataclass(frozen=True)
class RenderedPrompt:
    """A prompt rendered through one model's chat template into token ids."""

    prompt_id: str
    task: str
    messages_sha256: str
    input_ids: torch.Tensor
    """Token ids, shape ``[1, seq_len]``, dtype ``torch.long``."""
    input_ids_sha256: str
    chat_template_sha256: str
    template_kwargs: dict[str, Any]
    model_revision: str | None
    suite_name: str
    suite_sha256: str

    def header_fields(self) -> dict[str, Any]:
        """The fields a trajectory or result header records for this input."""
        return {
            "prompt_id": self.prompt_id,
            "prompt_sha256": self.messages_sha256,
            "prompt_suite": self.suite_name,
            "prompt_suite_sha256": self.suite_sha256,
            "chat_template_sha256": self.chat_template_sha256,
            "template_kwargs": dict(self.template_kwargs),
            "model_revision": self.model_revision,
            "input_ids_sha256": self.input_ids_sha256,
            "seq_len": int(self.input_ids.shape[-1]),
        }


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------


def suite_sha256(
    header: Mapping[str, Any], prompts: Sequence[PromptEntry | Mapping[str, Any]]
) -> str:
    """SHA-256 over the header and every prompt record, independent of order."""
    head = {k: v for k, v in header.items() if k != "suite_sha256"}
    records = []
    for p in prompts:
        d = p.to_dict() if isinstance(p, PromptEntry) else dict(p)
        d.pop("messages", None)
        records.append(d)
    records.sort(key=lambda d: str(d.get("prompt_id")))
    return _sha256(canonical_json({"header": head, "prompts": records}))


@dataclass
class PromptSuite:
    """A verified, versioned set of prompts. Construct with :meth:`load`."""

    name: str
    description: str
    sources: tuple[PromptSource, ...]
    prompts: tuple[PromptEntry, ...]
    suite_sha256: str = field(default="")

    # -- construction ------------------------------------------------------

    @classmethod
    def build(
        cls,
        name: str,
        description: str,
        sources: Sequence[PromptSource],
        prompts: Sequence[PromptEntry],
    ) -> PromptSuite:
        """Assemble a new suite and compute its hash (used to write a manifest)."""
        suite = cls(name, description, tuple(sources), tuple(prompts))
        suite._check_consistency()
        suite.suite_sha256 = suite_sha256(suite._header(), suite.prompts)
        return suite

    @classmethod
    def load(cls, name_or_path: str | Path) -> PromptSuite:
        """Load and verify a suite by name (``"core-v1"``) or by file path.

        A bare name is looked up among the manifests shipped with TorchBridge.
        Raises :class:`PromptIntegrityError` if any hash does not match and
        :class:`PromptSuiteError` if the file is malformed.
        """
        text, expected_name = _read_manifest(name_or_path)
        return cls.from_jsonl(text, expected_name=expected_name)

    @classmethod
    def from_jsonl(cls, text: str, expected_name: str | None = None) -> PromptSuite:
        """Parse and verify manifest text."""
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            raise PromptSuiteError("prompt suite manifest is empty")
        try:
            records = [json.loads(ln) for ln in lines]
        except json.JSONDecodeError as exc:
            raise PromptSuiteError(
                f"prompt suite manifest is not JSONL: {exc}"
            ) from exc
        header, prompt_records = records[0], records[1:]
        suite = cls._from_records(header, prompt_records)
        if expected_name is not None and suite.name != expected_name:
            raise PromptSuiteError(
                f"manifest declares suite {suite.name!r} but was loaded as "
                f"{expected_name!r}"
            )
        return suite

    @classmethod
    def _from_records(cls, header: Any, prompt_records: list[Any]) -> PromptSuite:
        if not isinstance(header, dict) or header.get("kind") != "suite":
            raise PromptSuiteError("first line of a prompt suite must be the header")
        if header.get("schema") != PROMPT_SUITE_SCHEMA:
            raise PromptSuiteError(
                f"not a prompt suite: schema is {header.get('schema')!r}, "
                f"expected {PROMPT_SUITE_SCHEMA!r}"
            )
        version = header.get("schema_version")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise PromptSuiteError(f"invalid schema_version {version!r}")
        if version > PROMPT_SUITE_SCHEMA_VERSION:
            raise PromptSuiteError(
                f"prompt suite schema_version {version} is newer than this "
                f"TorchBridge supports ({PROMPT_SUITE_SCHEMA_VERSION}); upgrade "
                "TorchBridge to load it"
            )
        _check_keys("suite header", header, _HEADER_KEYS)
        name = header["name"]
        if not isinstance(name, str) or not _SUITE_NAME_RE.match(name):
            raise PromptSuiteError(
                f"invalid suite name {name!r}; expected e.g. 'core-v1'"
            )
        if not isinstance(header["description"], str):
            raise PromptSuiteError("suite description must be a string")
        if not isinstance(header["sources"], list) or not header["sources"]:
            raise PromptSuiteError("suite must list at least one source")
        sources = tuple(_parse_source(s) for s in header["sources"])
        stored_suite_hash = header["suite_sha256"]

        prompts = tuple(_parse_prompt(r) for r in prompt_records)
        suite = cls(name, header["description"], sources, prompts, stored_suite_hash)
        suite._check_consistency()

        actual = suite_sha256(header, prompt_records)
        if actual != stored_suite_hash:
            raise PromptIntegrityError(
                f"suite {name!r} does not match its suite_sha256 (recorded "
                f"{str(stored_suite_hash)[:16]}..., computed {actual[:16]}...); a "
                "prompt record or the header was changed, added or removed"
            )
        return suite

    def _check_consistency(self) -> None:
        if not self.prompts:
            raise PromptSuiteError(f"suite {self.name!r} has no prompts")
        by_source = {s.source: s for s in self.sources}
        if len(by_source) != len(self.sources):
            raise PromptSuiteError("a source is listed more than once")
        seen: set[str] = set()
        for p in self.prompts:
            if p.prompt_id in seen:
                raise PromptSuiteError(f"duplicate prompt_id {p.prompt_id!r}")
            seen.add(p.prompt_id)
            src = by_source.get(p.source)
            if src is None:
                raise PromptSuiteError(
                    f"prompt {p.prompt_id!r} uses source {p.source!r}, which the "
                    "header does not list (its licence would be unrecorded)"
                )
            if src.revision != p.source_revision:
                raise PromptSuiteError(
                    f"prompt {p.prompt_id!r} pins {p.source} at "
                    f"{p.source_revision}, but the header pins it at {src.revision}"
                )

    # -- access ------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.prompts)

    def __iter__(self) -> Iterator[PromptEntry]:
        return iter(self.prompts)

    def get(self, prompt_id: str) -> PromptEntry:
        for p in self.prompts:
            if p.prompt_id == prompt_id:
                return p
        raise KeyError(prompt_id)

    @property
    def tasks(self) -> tuple[str, ...]:
        """Task types in first-appearance order."""
        return tuple(dict.fromkeys(p.task for p in self.prompts))

    def by_task(self) -> dict[str, tuple[PromptEntry, ...]]:
        """Prompts grouped by task type."""
        return {t: tuple(p for p in self.prompts if p.task == t) for t in self.tasks}

    # -- serialisation -----------------------------------------------------

    def _header(self) -> dict[str, Any]:
        return {
            "kind": "suite",
            "schema": PROMPT_SUITE_SCHEMA,
            "schema_version": PROMPT_SUITE_SCHEMA_VERSION,
            "name": self.name,
            "description": self.description,
            "sources": [s.to_dict() for s in self.sources],
        }

    def to_jsonl(self) -> str:
        """Manifest text: header line, then one line per prompt."""
        header = self._header()
        header["suite_sha256"] = self.suite_sha256
        lines = [json.dumps(header, ensure_ascii=False)]
        lines += [json.dumps(p.to_dict(), ensure_ascii=False) for p in self.prompts]
        return "\n".join(lines) + "\n"

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.write_text(self.to_jsonl(), encoding="utf-8")
        return out

    # -- verification against the published dataset ------------------------

    def verify_against_source(
        self, fetch_row: Callable[[PromptEntry], Mapping[str, Any]] | None = None
    ) -> None:
        """Re-fetch every prompt from its pinned dataset revision and check it.

        ``fetch_row`` returns the dataset row for an entry; by default it uses
        :func:`fetch_dataset_row` (``datasets.load_dataset`` at the pinned
        revision; needs the network or a local cache). Raises
        :class:`PromptIntegrityError` on the first prompt whose rebuilt
        messages do not hash to ``messages_sha256``.
        """
        fetch = fetch_row or _default_fetcher()
        for p in self.prompts:
            rebuilt = PromptEntry.from_row(
                prompt_id=p.prompt_id,
                task=p.task,
                source=p.source,
                source_config=p.source_config,
                source_split=p.source_split,
                source_revision=p.source_revision,
                row=p.row,
                builder=p.builder,
                dataset_row=fetch(p),
            )
            if rebuilt.messages_sha256 != p.messages_sha256:
                raise PromptIntegrityError(
                    f"prompt {p.prompt_id!r} does not match {p.source}@"
                    f"{p.source_revision[:12]} row {p.row}: the published text "
                    "hashes differently from the manifest"
                )

    # -- rendering ---------------------------------------------------------

    def render(
        self,
        tokenizer: Any,
        template_kwargs: Mapping[str, Any] | None = None,
        *,
        model_revision: str | None = None,
        chat_template: str | None = None,
    ) -> Iterator[RenderedPrompt]:
        """Render each prompt through ``tokenizer``'s chat template.

        ``template_kwargs`` are passed to ``apply_chat_template`` and recorded;
        they must be JSON-serialisable for that reason. ``model_revision``, if
        given, must be a full commit hash (see :func:`resolve_model_revision`).
        ``chat_template`` overrides the tokenizer's own template.
        """
        kwargs = dict(template_kwargs or {})
        try:
            canonical_json(kwargs)
        except (TypeError, ValueError) as exc:
            raise PromptSuiteError(
                f"template_kwargs must be JSON-serialisable to be recorded: {exc}"
            ) from exc
        reserved = {"add_generation_prompt", "tokenize", "chat_template"} & set(kwargs)
        if reserved:
            raise PromptSuiteError(
                f"template_kwargs may not set {sorted(reserved)}; the suite fixes them"
            )
        if model_revision is not None:
            validate_revision(model_revision)

        template = (
            chat_template
            if chat_template is not None
            else getattr(tokenizer, "chat_template", None)
        )
        if not template:
            raise PromptSuiteError(
                "tokenizer has no chat template; pass chat_template= explicitly "
                "rather than feeding raw text to an instruction-tuned model"
            )
        template_hash = chat_template_sha256(template)

        for p in self.prompts:
            text = tokenizer.apply_chat_template(
                p.messages_list(),
                add_generation_prompt=True,
                tokenize=False,
                chat_template=template,
                **kwargs,
            )
            if not isinstance(text, str) or not text:
                raise PromptSuiteError(
                    f"chat template produced no text for prompt {p.prompt_id!r}"
                )
            # The template already wrote any BOS / role tokens; adding special
            # tokens again would duplicate them.
            ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
            if not ids:
                raise PromptSuiteError(
                    f"prompt {p.prompt_id!r} rendered to zero tokens"
                )
            yield RenderedPrompt(
                prompt_id=p.prompt_id,
                task=p.task,
                messages_sha256=p.messages_sha256,
                input_ids=torch.tensor([ids], dtype=torch.long),
                input_ids_sha256=input_ids_sha256(ids),
                chat_template_sha256=template_hash,
                template_kwargs=kwargs,
                model_revision=model_revision,
                suite_name=self.name,
                suite_sha256=self.suite_sha256,
            )


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _check_keys(what: str, record: Mapping[str, Any], allowed: frozenset[str]) -> None:
    missing = allowed - set(record)
    extra = set(record) - allowed
    if missing:
        raise PromptSuiteError(f"{what} is missing {sorted(missing)}")
    if extra:
        raise PromptSuiteError(f"{what} has unknown keys {sorted(extra)}")


def _parse_source(record: Any) -> PromptSource:
    if not isinstance(record, dict):
        raise PromptSuiteError("each source must be an object")
    _check_keys("source", record, _SOURCE_KEYS)
    for k in _SOURCE_KEYS:
        if not isinstance(record[k], str) or not record[k]:
            raise PromptSuiteError(f"source {k!r} must be a non-empty string")
    if not _COMMIT_RE.match(record["revision"]):
        raise PromptSuiteError(
            f"source {record['source']!r} revision must be a full commit hash, "
            f"got {record['revision']!r}"
        )
    return PromptSource(**record)


def _parse_prompt(record: Any) -> PromptEntry:
    if not isinstance(record, dict) or record.get("kind") != "prompt":
        raise PromptSuiteError("every line after the header must be a prompt")
    pid = record.get("prompt_id")
    _check_keys(f"prompt {pid!r}", record, _PROMPT_KEYS)
    for k in ("prompt_id", "task", "source", "source_config", "source_split"):
        if not isinstance(record[k], str) or not record[k]:
            raise PromptSuiteError(f"prompt {pid!r}: {k!r} must be a non-empty string")
    row = record["row"]
    if not isinstance(row, int) or isinstance(row, bool) or row < 0:
        raise PromptSuiteError(f"prompt {pid!r}: row must be a non-negative integer")
    if not _COMMIT_RE.match(str(record["source_revision"])):
        raise PromptSuiteError(
            f"prompt {pid!r}: source_revision must be a full commit hash"
        )
    if record["builder"] not in BUILDERS:
        raise PromptSuiteError(f"prompt {pid!r}: unknown builder {record['builder']!r}")
    stored = record["messages_sha256"]
    if not isinstance(stored, str) or not _SHA256_RE.match(stored):
        raise PromptSuiteError(f"prompt {pid!r}: messages_sha256 is not a SHA-256")
    messages = _normalise_messages(record["messages"])
    actual = messages_sha256(messages)
    if actual != stored:
        raise PromptIntegrityError(
            f"prompt {pid!r} does not match its messages_sha256 (recorded "
            f"{stored[:16]}..., computed {actual[:16]}...); its text was changed"
        )
    return PromptEntry(
        prompt_id=record["prompt_id"],
        task=record["task"],
        source=record["source"],
        source_config=record["source_config"],
        source_split=record["source_split"],
        source_revision=record["source_revision"],
        row=row,
        builder=record["builder"],
        messages=tuple(messages),
        messages_sha256=stored,
    )


def _read_manifest(name_or_path: str | Path) -> tuple[str, str | None]:
    """Return manifest text and, for a bare name, the name it must declare."""
    if isinstance(name_or_path, Path) or str(name_or_path).endswith(".jsonl"):
        path = Path(name_or_path)
        try:
            return path.read_text(encoding="utf-8"), None
        except OSError as exc:
            raise PromptSuiteError(f"cannot read prompt suite {path}: {exc}") from exc
    name = str(name_or_path)
    if not _SUITE_NAME_RE.match(name):
        raise PromptSuiteError(
            f"invalid suite name {name!r}; expected e.g. 'core-v1', or a path "
            "ending in .jsonl"
        )
    res = resources.files("torchbridge.testing").joinpath(
        "prompt_suites", f"{name}.jsonl"
    )
    if not res.is_file():
        raise PromptSuiteError(
            f"no prompt suite named {name!r}; available: {available_suites()}"
        )
    return res.read_text(encoding="utf-8"), name


def available_suites() -> list[str]:
    """Names of the prompt suites shipped with TorchBridge."""
    root = resources.files("torchbridge.testing").joinpath("prompt_suites")
    if not root.is_dir():
        return []
    return sorted(
        e.name[: -len(".jsonl")] for e in root.iterdir() if e.name.endswith(".jsonl")
    )


# ---------------------------------------------------------------------------
# Revisions, tokenizers and dataset access (optional dependencies)
# ---------------------------------------------------------------------------


def validate_revision(revision: str) -> str:
    """Return ``revision`` if it is a full 40-character commit hash, else raise.

    A branch or tag (``"main"``, ``"v1.0"``) can point at different weights on
    different days, which is exactly what pinning is meant to prevent.
    """
    if not isinstance(revision, str) or not _COMMIT_RE.match(revision):
        raise PromptSuiteError(
            f"model revision must be a full 40-character commit hash, got "
            f"{revision!r}; resolve a branch or tag with resolve_model_revision()"
        )
    return revision


def resolve_model_revision(model_id: str, revision: str = "main") -> str:
    """Resolve a branch, tag or short hash to the full commit hash on the Hub.

    Needs ``huggingface_hub`` and network access. A full hash is returned
    unchanged without contacting the Hub.
    """
    if isinstance(revision, str) and _COMMIT_RE.match(revision):
        return revision
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - transformers pulls it in
        raise PromptSuiteError(
            "resolving a model revision needs huggingface_hub; pass a full "
            "commit hash instead"
        ) from exc
    sha = HfApi().model_info(model_id, revision=revision).sha
    return validate_revision(str(sha))


def load_tokenizer(model_id: str, revision: str, **kwargs: Any) -> Any:
    """Load a tokenizer at a pinned commit (the same one the weights use)."""
    validate_revision(revision)
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, revision=revision, **kwargs)


def fetch_dataset_row(entry: PromptEntry) -> Mapping[str, Any]:
    """Fetch an entry's dataset row from its pinned revision via ``datasets``."""
    return _default_fetcher()(entry)


def _default_fetcher() -> Callable[[PromptEntry], Mapping[str, Any]]:
    cache: dict[tuple[str, str, str, str], Any] = {}

    def fetch(entry: PromptEntry) -> Mapping[str, Any]:
        key = (
            entry.source,
            entry.source_config,
            entry.source_split,
            entry.source_revision,
        )
        if key not in cache:
            try:
                from datasets import load_dataset
            except ImportError as exc:
                raise PromptSuiteError(
                    "verifying against the source needs the 'datasets' package "
                    "(pip install torchbridge-ml[all])"
                ) from exc
            cache[key] = load_dataset(
                entry.source,
                entry.source_config,
                split=entry.source_split,
                revision=entry.source_revision,
            )
        return cache[key][entry.row]

    return fetch
