# SPDX-License-Identifier: Apache-2.0
"""
Trajectory Record File Format

One file holds one device's decode of one prompt: one file per (device, model,
dtype, prompt, decode mode). Every device is recorded on its own, so two
independent runs on the same fixed tokens can be compared offline, which the
record/replay pair in :mod:`torchbridge.testing.trace_validator` cannot do.

What a step keeps, and why:

- ``fed_token`` and ``argmax_token``, so the token chosen at each step is
  stored, not recovered by diffing growing prefixes.
- the top-k ids and logits in the model's own output dtype. A bfloat16 run
  stores bfloat16; upcasting would double the size and add nothing.
- ``logsumexp`` over the full vocabulary, so a kept logit converts to an exact
  log-probability (``logit - logsumexp``).
- ``margin`` (top-1 minus top-2) and ``max_abs_logit``, which decide whether a
  numerical difference can flip a token.
- the SHA-256 of the full logit vector's raw bytes, so a bit-identical rerun is
  checkable without storing the vector.

Steps are stored columnar, as tensors of shape ``[steps]`` or ``[steps, k]``.

On disk the file is a :func:`torch.save` of a flat dict: the header keys plus a
``steps`` dict of tensors. It is read with ``weights_only=True``, the same rule
as :meth:`SplitTraceRecord.load`, because a trajectory is carried here from
another machine. Floats are stored as binary tensors, so a round trip is exact,
including NaN and infinity, which are stored as measured and never rejected or
replaced.

Any change to the set of keys bumps :data:`TRAJECTORY_SCHEMA_VERSION`. A reader
rejects unknown keys rather than dropping them, and rejects a version newer than
it understands; a newer reader converts older versions on read, the same way a
v1 :class:`SplitTraceRecord` file is converted here.

Usage::

    from torchbridge.testing.trajectory import TrajectoryRecord, load_trajectory

    rec = load_trajectory("runs/h100/qwen3-8b/bfloat16/gsm8k-0042/forced_cached.pt")
    rec.header["token_source"]           # "ref:3f9a..."
    rec.steps.margin[:5]                 # tensor([...], dtype=torch.float64)
    rec.steps.topk_logits.dtype          # torch.bfloat16
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch

from torchbridge.testing.trace_validator import SplitTraceRecord

TRAJECTORY_SCHEMA = "torchbridge.trajectory"
"""Value of the ``schema`` key. Tells a trajectory apart from a split record."""

TRAJECTORY_SCHEMA_VERSION = 1
"""Schema version written by this build, and the newest it can read."""

TRAJECTORY_MODES = ("recompute", "forced_cached", "free_run", "handoff")
"""Decode modes. ``recompute`` is what the trace validator does today."""

SELF_ARGMAX = "self_argmax"
"""``token_source`` for a run fed its own greedy choice at every step."""

NO_TOKEN_FED = -1
"""``fed_token`` value for a step that appended no token, such as the prefill."""

DEFAULT_TOP_K = 256

HEADER_FIELDS = (
    "schema",
    "schema_version",
    "device",
    "dtype",
    "model_id",
    "model_revision",
    "model_fingerprint",
    "prompt_id",
    "prompt_sha256",
    "chat_template_sha256",
    "mode",
    "token_source",
    "top_k",
    "logits_hash_dtype",
    "env",
)
"""Every header key, in on-disk order. All are present in every file."""

_REQUIRED_STR_FIELDS = ("device", "dtype", "logits_hash_dtype")
_OPTIONAL_STR_FIELDS = (
    "model_id",
    "model_revision",
    "model_fingerprint",
    "prompt_id",
)
_OPTIONAL_SHA256_FIELDS = ("prompt_sha256", "chat_template_sha256")

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_REF_SOURCE = re.compile(r"ref:[0-9a-f]{64}")

CONVERTED_HASH_DTYPE = "float32 (converted)"
"""``logits_hash_dtype`` of a file converted from a v1 split record.

The old format stored logits upcast to float32, so the hash is over float32
bytes, not over the dtype the model produced. It does not match the hash of a
native trajectory of the same run unless that run was float32.
"""


class TrajectoryFormatError(ValueError):
    """A trajectory file or record is malformed or has an unreadable version."""


def token_list_sha256(tokens: Sequence[int] | torch.Tensor) -> str:
    """SHA-256 of a token id list, as used in ``token_source = "ref:<hash>"``.

    The bytes hashed are the ids as little-endian int32, in order, so the same
    list gives the same hash whatever container it came in.
    """
    ids = torch.as_tensor(tokens, dtype=torch.int64).reshape(-1)
    if ids.numel() and (ids.min() < 0 or ids.max() > torch.iinfo(torch.int32).max):
        raise ValueError("token ids must be in [0, 2**31 - 1]")
    data = ids.to(torch.int32).numpy().astype("<i4").tobytes()
    return hashlib.sha256(data).hexdigest()


def reference_token_source(tokens: Sequence[int] | torch.Tensor) -> str:
    """``token_source`` value for a run fed a fixed reference token list."""
    return f"ref:{token_list_sha256(tokens)}"


def logits_sha256(logits: torch.Tensor) -> bytes:
    """SHA-256 digest of a logit vector's raw bytes, in its own dtype.

    Byte order is the machine's native order, little-endian on every platform
    TorchBridge supports.
    """
    flat = logits.detach().cpu().contiguous().reshape(-1)
    return hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).digest()


def make_header(
    *,
    device: str,
    dtype: str,
    mode: str,
    top_k: int,
    logits_hash_dtype: str,
    token_source: str = SELF_ARGMAX,
    model_id: str | None = None,
    model_revision: str | None = None,
    model_fingerprint: str | None = None,
    prompt_id: str | None = None,
    prompt_sha256: str | None = None,
    chat_template_sha256: str | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a complete header dict. A value not known is ``None``, never guessed.

    ``device`` and ``dtype`` describe what actually ran: the resolved device,
    not the name the operator typed.
    """
    header: dict[str, Any] = {
        "schema": TRAJECTORY_SCHEMA,
        "schema_version": TRAJECTORY_SCHEMA_VERSION,
        "device": device,
        "dtype": dtype,
        "model_id": model_id,
        "model_revision": model_revision,
        "model_fingerprint": model_fingerprint,
        "prompt_id": prompt_id,
        "prompt_sha256": prompt_sha256,
        "chat_template_sha256": chat_template_sha256,
        "mode": mode,
        "token_source": token_source,
        "top_k": top_k,
        "logits_hash_dtype": logits_hash_dtype,
        "env": dict(env) if env is not None else {},
    }
    validate_header(header)
    return header


def validate_header(header: Any) -> None:
    """Raise :class:`TrajectoryFormatError` unless ``header`` is a valid v1 header."""
    if not isinstance(header, dict):
        raise TrajectoryFormatError(
            f"header must be a dict, got {type(header).__name__}"
        )
    missing = [k for k in HEADER_FIELDS if k not in header]
    if missing:
        raise TrajectoryFormatError(f"header is missing keys: {', '.join(missing)}")
    unknown = sorted(str(k) for k in header if k not in HEADER_FIELDS)
    if unknown:
        raise TrajectoryFormatError(
            f"header has unknown keys: {', '.join(unknown)} (a new key needs a "
            f"new schema_version)"
        )
    if header["schema"] != TRAJECTORY_SCHEMA:
        raise TrajectoryFormatError(
            f"schema is {header['schema']!r}, expected {TRAJECTORY_SCHEMA!r}"
        )
    _check_version(header["schema_version"], "header")
    for key in _REQUIRED_STR_FIELDS:
        if not isinstance(header[key], str) or not header[key]:
            raise TrajectoryFormatError(f"{key} must be a non-empty string")
    for key in _OPTIONAL_STR_FIELDS:
        if header[key] is not None and (
            not isinstance(header[key], str) or not header[key]
        ):
            raise TrajectoryFormatError(f"{key} must be a non-empty string or None")
    for key in _OPTIONAL_SHA256_FIELDS:
        value = header[key]
        if value is not None and (
            not isinstance(value, str) or not _SHA256_HEX.fullmatch(value)
        ):
            raise TrajectoryFormatError(
                f"{key} must be 64 lowercase hex characters or None, got {value!r}"
            )
    if header["mode"] not in TRAJECTORY_MODES:
        raise TrajectoryFormatError(
            f"mode is {header['mode']!r}, expected one of {', '.join(TRAJECTORY_MODES)}"
        )
    source = header["token_source"]
    if not isinstance(source, str) or not (
        source == SELF_ARGMAX or _REF_SOURCE.fullmatch(source)
    ):
        raise TrajectoryFormatError(
            f"token_source must be {SELF_ARGMAX!r} or 'ref:<64 hex sha256>', "
            f"got {source!r}"
        )
    top_k = header["top_k"]
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise TrajectoryFormatError(f"top_k must be a positive int, got {top_k!r}")
    env = header["env"]
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        raise TrajectoryFormatError("env must be a dict of str to str")


def _check_version(version: Any, where: str) -> None:
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise TrajectoryFormatError(
            f"{where}: schema_version must be a positive int, got {version!r}"
        )
    if version > TRAJECTORY_SCHEMA_VERSION:
        raise TrajectoryFormatError(
            f"{where} was written with trajectory schema v{version}, but this "
            f"build understands at most v{TRAJECTORY_SCHEMA_VERSION} — upgrade "
            f"TorchBridge to read it"
        )


@dataclass
class TrajectorySteps:
    """Per-step columns of a trajectory. Row ``i`` is step ``i + 1``.

    Attributes:
        fed_token: int32 ``[steps]``. Token appended to the context before this
            step, or :data:`NO_TOKEN_FED` when none was (the prefill step).
        argmax_token: int32 ``[steps]``. This device's greedy choice.
        topk_ids: int32 ``[steps, k]``, highest logit first.
        topk_logits: ``[steps, k]`` in the model's output dtype, not upcast.
        logsumexp: float64 ``[steps]``, over the full vocabulary.
        margin: float64 ``[steps]``, top-1 minus top-2 logit of the full vector.
        max_abs_logit: float64 ``[steps]``.
        logits_sha256: uint8 ``[steps, 32]``, SHA-256 of the full logit vector's
            raw bytes.
    """

    fed_token: torch.Tensor
    argmax_token: torch.Tensor
    topk_ids: torch.Tensor
    topk_logits: torch.Tensor
    logsumexp: torch.Tensor
    margin: torch.Tensor
    max_abs_logit: torch.Tensor
    logits_sha256: torch.Tensor

    def __len__(self) -> int:
        return int(self.fed_token.shape[0])

    @classmethod
    def from_logits(
        cls,
        logits: Sequence[torch.Tensor] | torch.Tensor,
        fed_tokens: Sequence[int] | torch.Tensor,
        top_k: int = DEFAULT_TOP_K,
    ) -> TrajectorySteps:
        """Summarise full last-position logit vectors, one per step.

        Args:
            logits: ``[steps, vocab]`` tensor, or a sequence of ``[vocab]`` (or
                ``[1, vocab]``) tensors. Their dtype is kept for the top-k
                logits and the hash.
            fed_tokens: One id per step; :data:`NO_TOKEN_FED` where no token was
                appended.
            top_k: Logits to keep per step. Clamped to the vocabulary size.

        Raises:
            ValueError: On mismatched lengths, a batch larger than 1, a
                vocabulary smaller than 2 or a non-floating dtype.
        """
        if isinstance(logits, torch.Tensor):
            rows = list(logits) if logits.ndim == 2 else [logits]
        else:
            rows = list(logits)
        vectors = [_as_vector(r) for r in rows]
        fed = torch.as_tensor(fed_tokens, dtype=torch.int64).reshape(-1)
        if fed.numel() != len(vectors):
            raise ValueError(
                f"{len(vectors)} logit vectors but {fed.numel()} fed tokens"
            )
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be a positive int, got {top_k!r}")
        if fed.numel() and (
            fed.min() < NO_TOKEN_FED or fed.max() > torch.iinfo(torch.int32).max
        ):
            raise ValueError(f"fed tokens must be in [{NO_TOKEN_FED}, 2**31 - 1]")
        if not vectors:
            dtype = logits.dtype if isinstance(logits, torch.Tensor) else torch.float32
            return cls(
                fed_token=torch.empty(0, dtype=torch.int32),
                argmax_token=torch.empty(0, dtype=torch.int32),
                topk_ids=torch.empty(0, top_k, dtype=torch.int32),
                topk_logits=torch.empty(0, top_k, dtype=dtype),
                logsumexp=torch.empty(0, dtype=torch.float64),
                margin=torch.empty(0, dtype=torch.float64),
                max_abs_logit=torch.empty(0, dtype=torch.float64),
                logits_sha256=torch.empty(0, 32, dtype=torch.uint8),
            )
        vocab = vectors[0].numel()
        dtype = vectors[0].dtype
        for v in vectors:
            if v.numel() != vocab or v.dtype != dtype:
                raise ValueError("every logit vector must share one size and dtype")
        if not dtype.is_floating_point:
            raise ValueError(f"logits must be floating point, got {dtype}")
        if vocab < 2:
            raise ValueError("a margin needs a vocabulary of at least 2")
        k = min(top_k, vocab)

        full = torch.stack(vectors)
        wide = full.double()
        top_vals, top_ids = full.topk(k, dim=-1)
        top2 = wide.topk(2, dim=-1).values
        digests = [
            torch.frombuffer(bytearray(logits_sha256(v)), dtype=torch.uint8)
            for v in vectors
        ]
        return cls(
            fed_token=fed.to(torch.int32),
            argmax_token=full.argmax(dim=-1).to(torch.int32),
            topk_ids=top_ids.to(torch.int32),
            topk_logits=top_vals,
            logsumexp=torch.logsumexp(wide, dim=-1),
            margin=top2[:, 0] - top2[:, 1],
            max_abs_logit=wide.abs().amax(dim=-1),
            logits_sha256=torch.stack(digests),
        )

    def validate(self, top_k: int | None = None) -> None:
        """Raise :class:`TrajectoryFormatError` on a wrong dtype, shape or id."""
        fed = self.fed_token
        n = int(fed.shape[0]) if isinstance(fed, torch.Tensor) and fed.ndim else -1
        specs: dict[str, tuple[torch.dtype | None, tuple[int, ...]]] = {
            "fed_token": (torch.int32, (n,)),
            "argmax_token": (torch.int32, (n,)),
            "topk_ids": (torch.int32, (n, -1)),
            "topk_logits": (None, (n, -1)),
            "logsumexp": (torch.float64, (n,)),
            "margin": (torch.float64, (n,)),
            "max_abs_logit": (torch.float64, (n,)),
            "logits_sha256": (torch.uint8, (n, 32)),
        }
        for name, (dtype, shape) in specs.items():
            value = getattr(self, name)
            if not isinstance(value, torch.Tensor):
                raise TrajectoryFormatError(
                    f"steps.{name} must be a tensor, got {type(value).__name__}"
                )
            if dtype is not None and value.dtype != dtype:
                raise TrajectoryFormatError(
                    f"steps.{name} must be {dtype}, got {value.dtype}"
                )
            if value.ndim != len(shape) or any(
                want not in (-1, got) for want, got in zip(shape, value.shape)
            ):
                raise TrajectoryFormatError(
                    f"steps.{name} has shape {tuple(value.shape)}, expected "
                    f"{tuple('k' if s == -1 else s for s in shape)}"
                )
        if not self.topk_logits.dtype.is_floating_point:
            raise TrajectoryFormatError(
                f"steps.topk_logits must be floating point, got "
                f"{self.topk_logits.dtype}"
            )
        if self.topk_ids.shape[1] != self.topk_logits.shape[1]:
            raise TrajectoryFormatError(
                f"steps.topk_ids keeps {self.topk_ids.shape[1]} per step but "
                f"steps.topk_logits keeps {self.topk_logits.shape[1]}"
            )
        if top_k is not None and self.topk_ids.shape[1] != top_k:
            raise TrajectoryFormatError(
                f"header top_k is {top_k} but steps keep {self.topk_ids.shape[1]}"
            )
        if n and int(self.fed_token.min()) < NO_TOKEN_FED:
            raise TrajectoryFormatError(
                f"steps.fed_token must be >= {NO_TOKEN_FED} (no token fed)"
            )
        for name in ("argmax_token", "topk_ids"):
            value = getattr(self, name)
            if value.numel() and int(value.min()) < 0:
                raise TrajectoryFormatError(f"steps.{name} has a negative token id")

    def to_dict(self) -> dict[str, torch.Tensor]:
        # clone() so a view saves only its own elements, not its base storage.
        return {
            f.name: getattr(self, f.name).detach().cpu().contiguous().clone()
            for f in fields(self)
        }

    @classmethod
    def from_dict(cls, data: Any) -> TrajectorySteps:
        if not isinstance(data, dict):
            raise TrajectoryFormatError(
                f"steps must be a dict of tensors, got {type(data).__name__}"
            )
        names = [f.name for f in fields(cls)]
        missing = [n for n in names if n not in data]
        if missing:
            raise TrajectoryFormatError(f"steps is missing keys: {', '.join(missing)}")
        unknown = sorted(str(k) for k in data if k not in names)
        if unknown:
            raise TrajectoryFormatError(
                f"steps has unknown keys: {', '.join(unknown)} (a new key needs a "
                f"new schema_version)"
            )
        steps = cls(**{n: data[n] for n in names})
        steps.validate()
        return steps


def _as_vector(t: torch.Tensor) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"logits must be tensors, got {type(t).__name__}")
    if t.ndim == 2 and t.shape[0] == 1:
        t = t[0]
    if t.ndim != 1:
        raise ValueError(
            f"each step's logits must be [vocab] or [1, vocab] (one prompt per "
            f"trajectory), got shape {tuple(t.shape)}"
        )
    return t.detach().cpu()


@dataclass
class TrajectoryRecord:
    """One device's decode of one prompt, in one dtype and decode mode.

    Attributes:
        header: Header dict with every key in :data:`HEADER_FIELDS`; build it
            with :func:`make_header`.
        steps: Per-step columns.
    """

    header: dict[str, Any]
    steps: TrajectorySteps

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    def validate(self) -> None:
        """Raise :class:`TrajectoryFormatError` if the record cannot be written."""
        validate_header(self.header)
        if not isinstance(self.steps, TrajectorySteps):
            raise TrajectoryFormatError("steps must be a TrajectorySteps")
        self.steps.validate(top_k=self.header["top_k"])

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        payload: dict[str, Any] = {k: self.header[k] for k in HEADER_FIELDS}
        payload["env"] = dict(self.header["env"])
        payload["steps"] = self.steps.to_dict()
        return payload

    def save(self, path: str | os.PathLike[str]) -> None:
        """Validate, then write to ``path`` via :func:`torch.save`.

        Written to a temporary file in the same directory and renamed into
        place, so a crash mid-write never leaves a truncated trajectory under
        the final name. Parent directories are created.
        """
        payload = self.to_dict()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            torch.save(payload, tmp)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink()

    @classmethod
    def from_dict(cls, payload: Any, source: str = "payload") -> TrajectoryRecord:
        """Build a record from a loaded payload, rejecting anything malformed."""
        if not isinstance(payload, dict):
            raise TrajectoryFormatError(
                f"{source} is not a dict, got {type(payload).__name__}"
            )
        if payload.get("schema") != TRAJECTORY_SCHEMA:
            raise TrajectoryFormatError(
                f"{source} has schema {payload.get('schema')!r}, expected "
                f"{TRAJECTORY_SCHEMA!r}"
            )
        # Version first, so a newer file says "upgrade", not "unknown keys".
        _check_version(payload.get("schema_version"), source)
        if "steps" not in payload:
            raise TrajectoryFormatError(f"{source} has no steps")
        header = {k: v for k, v in payload.items() if k != "steps"}
        try:
            validate_header(header)
            steps = TrajectorySteps.from_dict(payload["steps"])
            steps.validate(top_k=header["top_k"])
        except TrajectoryFormatError as exc:
            raise TrajectoryFormatError(f"{source}: {exc}") from None
        return cls(header=header, steps=steps)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> TrajectoryRecord:
        """Read a trajectory written by :meth:`save`. See :func:`load_trajectory`
        to also accept v1 :class:`SplitTraceRecord` files."""
        return cls.from_dict(_load_payload(path), source=str(path))

    def relative_path(self) -> Path:
        """``<device>/<model_id>/<dtype>/<prompt_id>/<mode>.pt``.

        The one-file-per-(device, model, dtype, prompt, mode) layout. A ``/`` in
        a component (``Qwen/Qwen3-8B``) becomes ``--``, as in the HuggingFace
        cache, so each component stays one directory level.

        Raises:
            ValueError: If ``model_id`` or ``prompt_id`` is ``None``.
        """
        parts = []
        for key in ("device", "model_id", "dtype", "prompt_id"):
            value = self.header.get(key)
            if not value:
                raise ValueError(f"{key} is not set, so the file cannot be named")
            parts.append(_path_component(str(value)))
        return Path(*parts) / f"{self.header['mode']}.pt"

    @classmethod
    def from_split_record(
        cls, record: SplitTraceRecord, top_k: int = DEFAULT_TOP_K
    ) -> TrajectoryRecord:
        """Convert a v1 :class:`SplitTraceRecord` half.

        ``argmax_token[i]`` is the token the old code appended after step
        ``i + 1`` (``token_inputs[i + 1][..., -1]``), and for the last step
        ``outputs[-1].argmax()``. Every summary is computed from the stored full
        ``outputs``. The old file stored those as float32, so the hash is over
        float32 bytes and ``logits_hash_dtype`` says so. Fields the old file
        cannot supply (model id and revision, prompt identity) are ``None``.

        Raises:
            ValueError: If the record is not a language-model trace or holds a
                batch larger than 1.
        """
        if not record.is_lm:
            raise ValueError(
                "only a language-model split record can be converted; a "
                "non-LM record has no tokens"
            )
        n = len(record.outputs)
        if len(record.token_inputs) != n:
            raise ValueError(
                f"record has {n} outputs but {len(record.token_inputs)} inputs"
            )
        for t in record.token_inputs:
            if t.ndim != 2 or t.shape[0] != 1:
                raise ValueError(
                    f"token inputs must be [1, seq], got shape {tuple(t.shape)}"
                )
        grows = record.autoregressive and all(
            record.token_inputs[i + 1].shape[1] == record.token_inputs[i].shape[1] + 1
            for i in range(n - 1)
        )
        fed = [NO_TOKEN_FED] * n
        if grows:
            for i in range(1, n):
                fed[i] = int(record.token_inputs[i][0, -1])
        steps = TrajectorySteps.from_logits(record.outputs, fed, top_k=top_k)
        if grows and n and record.role == "record":
            # The appended token is what the old code chose; take it from the
            # input rather than re-deriving it, so ties resolve as they did. A
            # replay half was fed the leader's tokens, so its own choice comes
            # from its outputs, as from_logits already computed.
            steps.argmax_token[:-1] = torch.tensor(fed[1:], dtype=torch.int32)
        if record.role == "replay" and grows:
            source = reference_token_source(fed[1:])
        else:
            source = SELF_ARGMAX
        k = int(steps.topk_ids.shape[1]) if n else top_k
        header = make_header(
            device=record.tolerance_key or record.backend,
            dtype=record.dtype,
            mode="recompute",
            top_k=k,
            logits_hash_dtype=CONVERTED_HASH_DTYPE,
            token_source=source,
            model_fingerprint=record.env.get("model_fingerprint"),
            env={str(a): str(b) for a, b in record.env.items()},
        )
        return cls(header=header, steps=steps)


def _path_component(value: str) -> str:
    value = value.replace("/", "--").replace("\\", "--")
    if value in (".", ".."):
        raise ValueError(f"{value!r} is not a usable path component")
    return value


def _load_payload(path: str | os.PathLike[str]) -> Any:
    try:
        # weights_only=True: the file comes from another machine, so it is
        # untrusted. The payload is only tensors, strings, ints, None and
        # dicts, all of which this mode accepts.
        return torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise TrajectoryFormatError(
            f"{path} is not a readable trajectory file: {exc}"
        ) from exc


def load_trajectory(
    path: str | os.PathLike[str], top_k: int = DEFAULT_TOP_K
) -> TrajectoryRecord:
    """Read a trajectory, converting a v1 :class:`SplitTraceRecord` file on read.

    Dispatches on the ``schema`` key. A file without one is treated as a split
    record and converted by :meth:`TrajectoryRecord.from_split_record` with
    ``top_k``; the file itself is not changed.

    Raises:
        TrajectoryFormatError: If the file is malformed, has an unknown schema,
            or has a ``schema_version`` newer than this build.
    """
    payload = _load_payload(path)
    if isinstance(payload, dict) and "schema" not in payload:
        if "outputs" in payload and "token_inputs" in payload:
            try:
                split = SplitTraceRecord.load(str(path))
                return TrajectoryRecord.from_split_record(split, top_k=top_k)
            except (KeyError, ValueError) as exc:
                raise TrajectoryFormatError(
                    f"{path} looks like a split trace record but cannot be "
                    f"converted: {exc}"
                ) from exc
        raise TrajectoryFormatError(
            f"{path} has no 'schema' key and is not a split trace record"
        )
    return TrajectoryRecord.from_dict(payload, source=str(path))
