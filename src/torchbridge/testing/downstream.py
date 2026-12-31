# SPDX-License-Identifier: Apache-2.0
"""
Downstream task grading

Turns the completion a device actually generated into a per-prompt outcome,
so a numerical difference between two devices can be checked against what a
user sees: a different final answer, a function that no longer passes its
tests, invalid JSON, or a tool call with a different argument.

Graders take a decoded completion string plus the reference for the prompt.
They do not drive generation, so they can grade completions recorded earlier
on any device. All graders are deterministic and offline.

========================  ==========================================  ==================
Task                      Outcome per prompt                          Grader
========================  ==========================================  ==================
``"gsm8k"``               final answer equals the reference           :func:`grade_gsm8k`
``"humaneval"``           pass@1 against the task's tests             :func:`grade_humaneval`
``"json"``                JSON valid (and schema-valid if given)      :func:`grade_json`
``"function_call"``       name and canonical arguments match          :func:`grade_function_call`
========================  ==========================================  ==================

Each grader returns a :class:`Grade` holding ``outcome`` (correct against the
reference), ``extracted`` (the canonical extracted answer, used for agreement
between devices) and ``detail`` (a short, deterministic reason).

:func:`grade_completions` applies one grader to the completions of several
devices and returns one :class:`GradeRow` per (task, prompt id, device).
:meth:`GradeResults.outcome_for` gives the paired binary outcomes that an
exact McNemar test consumes; :meth:`GradeResults.agreement` reports whether two
devices extracted the same answer, since two devices can both be wrong in
different ways.

Code execution is opt-in. :func:`grade_humaneval` refuses to run anything
unless ``allow_execution=True`` is passed, because it executes model output.
See its docstring for what the subprocess does and does not protect against.

Usage::

    from torchbridge.testing.downstream import grade_completions

    res = grade_completions(
        "gsm8k",
        completions={
            "cuda": {"q1": "... #### 72", "q2": "... The answer is 1,000."},
            "rocm": {"q1": "... #### 72", "q2": "... The answer is 999."},
        },
        references={"q1": "72", "q2": "1000"},
    )
    res.outcome_for("cuda")         # [True, True]   (ordered by prompt id)
    res.outcome_for("rocm")         # [True, False]
    res.agreement("cuda", "rocm")   # answers agree on 1 of 2 prompts
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

GRADER_VERSION = "1"
"""Version of the grading rules. Bump it whenever any grader's output for a
given input can change, so stored rows say which rules produced them."""

TASKS = ("gsm8k", "humaneval", "json", "function_call")
"""Task names accepted by :func:`grade` and :func:`grade_completions`."""


class CodeExecutionNotAllowed(RuntimeError):
    """Raised when code grading is requested without ``allow_execution=True``."""


@dataclass(frozen=True)
class Grade:
    """Outcome of grading one completion."""

    outcome: bool
    """True when the completion is correct against the reference."""

    extracted: str | None
    """Canonical extracted answer, or None when nothing could be extracted.
    Two devices agree on a prompt when their ``extracted`` values are equal."""

    detail: str
    """Short deterministic reason, e.g. ``"ok"``, ``"no_marker"``,
    ``"timeout"``, ``"exit_code=1"``."""


# ---------------------------------------------------------------------------
# Arithmetic word problems (GSM8K-style)
# ---------------------------------------------------------------------------

# A number: optional sign, digits with optional thousands commas, optional
# decimal part. A trailing comma or full stop is not part of the number.
_NUMBER = r"-?\d(?:[\d,]*\d)?(?:\.\d+)?"
_MARKER_RE = re.compile(r"####|the answer is", re.IGNORECASE)
# Between the marker and the number: whitespace, ':', '=', '$', '*' (bold).
_AFTER_MARKER_RE = re.compile(r"[\s:=$*]*(" + _NUMBER + r")")


def normalize_number(text: str) -> str:
    """Normalise a number string for exact comparison.

    Removes thousands commas, a leading ``+`` and surrounding whitespace, and
    trailing zeros of a decimal part (so ``"72.0"`` and ``"72.50"`` become
    ``"72"`` and ``"72.5"``). ``"-0"`` becomes ``"0"``.

    Raises:
        ValueError: if ``text`` is not a plain decimal number.
    """
    s = text.strip().replace(",", "")
    if s.startswith("+"):
        s = s[1:]
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        raise ValueError(f"not a plain decimal number: {text!r}")
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    s = s.lstrip("0") or "0"
    if s.startswith("."):
        s = "0" + s
    return "-" + s if neg and s != "0" else s


def extract_final_answer(completion: str) -> str | None:
    """Extract the final answer of a GSM8K-style completion.

    The answer is the number that directly follows the **last** occurrence of
    a fixed marker, ``####`` or ``The answer is`` (case-insensitive), with only
    whitespace, ``:``, ``=``, ``$`` or ``*`` in between. Numbers elsewhere in
    the completion are ignored. Returns the normalised number
    (:func:`normalize_number`), or None when there is no marker or the last
    marker is not followed by a number.
    """
    markers = list(_MARKER_RE.finditer(completion))
    if not markers:
        return None
    m = _AFTER_MARKER_RE.match(completion, markers[-1].end())
    if m is None:
        return None
    return normalize_number(m.group(1))


def _reference_number(reference: str | int) -> str:
    if isinstance(reference, bool) or not isinstance(reference, (str, int)):
        raise TypeError(
            f"gsm8k reference must be str or int, got {type(reference).__name__}"
        )
    if isinstance(reference, int):
        return normalize_number(str(reference))
    # A full GSM8K solution ("... #### 72") is accepted as a reference.
    if _MARKER_RE.search(reference):
        ref = extract_final_answer(reference)
        if ref is None:
            raise ValueError(f"no number after the marker in reference {reference!r}")
        return ref
    return normalize_number(reference)


def grade_gsm8k(completion: str, reference: str | int) -> Grade:
    """Grade a GSM8K-style completion: final answer equals the reference.

    Args:
        completion: decoded completion.
        reference: the reference answer, as a number string (``"1,000"``), an
            int, or a full GSM8K solution ending in ``#### <answer>``. Floats
            are refused to avoid binary rounding in the reference.
    """
    ref = _reference_number(reference)
    got = extract_final_answer(completion)
    if got is None:
        return Grade(False, None, "no_marker")
    return Grade(got == ref, got, "ok" if got == ref else "wrong_answer")


# ---------------------------------------------------------------------------
# Structured output (JSON)
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```[A-Za-z0-9_+-]*[ \t]*\n(.*?)```", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def canonical_json(value: Any) -> str:
    """Serialise ``value`` canonically: sorted keys, no whitespace, UTF-8 kept."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def extract_json(text: str) -> tuple[Any, str]:
    """Extract and parse the JSON value in ``text``.

    The block is the content of the first fenced code block (```` ``` ````) if
    there is one, otherwise the whole text. Within it, parsing starts at the
    first ``{`` or ``[``, and any text after the end of that value is ignored.
    ``NaN`` and ``Infinity`` are rejected (not valid JSON).

    Returns:
        ``(value, "ok")`` on success, or ``(None, reason)`` with reason
        ``"no_json"`` or ``"invalid_json"``.
    """
    fence = _FENCE_RE.search(text)
    block = fence.group(1) if fence else text
    starts = [i for i in (block.find("{"), block.find("[")) if i >= 0]
    if not starts:
        return None, "no_json"
    decoder = json.JSONDecoder(parse_constant=_reject_constant)
    try:
        value, _ = decoder.raw_decode(block, min(starts))
    except ValueError:
        return None, "invalid_json"
    return value, "ok"


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}
_SCHEMA_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "const",
        "minItems",
        "maxItems",
        "$schema",
        "title",
        "description",
    }
)


def _type_ok(value: Any, name: str) -> bool:
    if name not in _JSON_TYPES:
        raise ValueError(f"unsupported schema type {name!r}")
    if isinstance(value, bool) and name not in ("boolean",):
        return False
    if name == "integer" and isinstance(value, float):
        return value.is_integer()
    return isinstance(value, _JSON_TYPES[name])


def _json_equal(a: Any, b: Any) -> bool:
    return canonical_json(a) == canonical_json(b)


def validate_schema(
    value: Any, schema: Mapping[str, Any], path: str = "$"
) -> str | None:
    """Check ``value`` against a JSON Schema subset; return None or an error.

    Supported keywords: ``type`` (one name or a list), ``properties``,
    ``required``, ``additionalProperties`` (bool or schema), ``items`` (one
    schema), ``enum``, ``const``, ``minItems``, ``maxItems``; ``$schema``,
    ``title`` and ``description`` are ignored. Any other keyword raises
    ``ValueError`` rather than being silently skipped, so a schema is never
    reported as satisfied on rules that were not checked.
    """
    unknown = set(schema) - _SCHEMA_KEYWORDS
    if unknown:
        raise ValueError(f"unsupported schema keywords: {sorted(unknown)}")
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(value, t) for t in types):
            return f"{path}: expected type {schema['type']}"
    if "const" in schema and not _json_equal(value, schema["const"]):
        return f"{path}: does not equal const"
    if "enum" in schema and not any(_json_equal(value, e) for e in schema["enum"]):
        return f"{path}: not in enum"
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                return f"{path}: missing required property {key!r}"
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for key in sorted(value):
            sub = f"{path}.{key}"
            if key in props:
                err = validate_schema(value[key], props[key], sub)
            elif extra is False:
                err = f"{path}: additional property {key!r} not allowed"
            elif isinstance(extra, Mapping):
                err = validate_schema(value[key], extra, sub)
            else:
                err = None
            if err:
                return err
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            return f"{path}: fewer than {schema['minItems']} items"
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            return f"{path}: more than {schema['maxItems']} items"
        if "items" in schema:
            for i, item in enumerate(value):
                err = validate_schema(item, schema["items"], f"{path}[{i}]")
                if err:
                    return err
    return None


def grade_json(completion: str, schema: Mapping[str, Any] | None = None) -> Grade:
    """Grade structured output: the extracted JSON parses (and fits ``schema``).

    Extraction follows :func:`extract_json`. ``extracted`` is the canonical
    serialisation of the parsed value, so key order and whitespace do not
    affect agreement. The schema check uses :func:`validate_schema`.
    """
    value, reason = extract_json(completion)
    if reason != "ok":
        return Grade(False, None, reason)
    extracted = canonical_json(value)
    if schema is not None:
        err = validate_schema(value, schema)
        if err is not None:
            return Grade(False, extracted, f"schema: {err}")
    return Grade(True, extracted, "ok")


# ---------------------------------------------------------------------------
# Function calling
# ---------------------------------------------------------------------------


def _normalise_call(obj: Any) -> tuple[str, Any] | None:
    """Return ``(name, arguments)`` from a call object, or None."""
    if not isinstance(obj, dict):
        return None
    if "function" in obj and isinstance(obj["function"], dict):
        obj = obj["function"]
    name = obj.get("name")
    if not isinstance(name, str):
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        # OpenAI-style: arguments serialised as a JSON string.
        try:
            args = json.loads(args, parse_constant=_reject_constant)
        except ValueError:
            return None
    if not isinstance(args, dict):
        return None
    return name, args


def parse_function_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """Parse the first function call in ``text``.

    A call is a JSON object ``{"name": ..., "arguments": {...}}``.
    ``"parameters"`` is accepted in place of ``"arguments"``, the arguments may
    be a JSON-encoded string, and the object may be wrapped as
    ``{"function": {...}}``. The object is taken from the first
    ``<tool_call>...</tool_call>`` block if present, otherwise as in
    :func:`extract_json`. A JSON list of calls yields its first element.
    Returns ``(name, arguments)`` or None.
    """
    tag = _TOOL_CALL_RE.search(text)
    value, reason = extract_json(tag.group(1) if tag else text)
    if reason != "ok":
        return None
    if isinstance(value, list):
        if not value:
            return None
        value = value[0]
    return _normalise_call(value)


def canonical_call(name: str, arguments: Mapping[str, Any]) -> str:
    """Canonical string for a call: ``name`` + canonical JSON of the arguments."""
    return f"{name}({canonical_json(dict(arguments))})"


def grade_function_call(completion: str, reference: Mapping[str, Any] | str) -> Grade:
    """Grade a function call: exact match of name and canonical arguments.

    Args:
        completion: decoded completion containing the call
            (see :func:`parse_function_call`).
        reference: the reference call, as a dict in the same format or a
            string that :func:`parse_function_call` accepts.

    Arguments are compared after canonical JSON serialisation, so key order
    and whitespace do not matter; values must match exactly (``"Paris"`` and
    ``"paris"`` differ, as do ``1`` and ``1.0``).
    """
    ref = (
        parse_function_call(reference)
        if isinstance(reference, str)
        else _normalise_call(dict(reference))
    )
    if ref is None:
        raise ValueError(f"reference is not a function call: {reference!r}")
    call = parse_function_call(completion)
    if call is None:
        return Grade(False, None, "no_call")
    try:
        got = canonical_call(*call)
    except ValueError:
        return Grade(False, None, "no_call")
    want = canonical_call(*ref)
    if got == want:
        return Grade(True, got, "ok")
    return Grade(False, got, "wrong_name" if call[0] != ref[0] else "wrong_arguments")


# ---------------------------------------------------------------------------
# Code (HumanEval-style pass@1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CodeTask:
    """Reference for a HumanEval-style task."""

    test: str
    """Test code. With ``entry_point`` set it must define ``check(candidate)``
    (HumanEval format); otherwise it is run as-is and must raise on failure."""

    entry_point: str | None = None
    """Name of the function under test; ``check(<entry_point>)`` is appended."""

    prompt: str = ""
    """Prompt prepended to the completion (signature and docstring)."""


# Prepended to the program. Replaces the socket constructors so that ordinary
# attempts to open a connection raise. This is a guard against accidents, not
# an isolation boundary: code can undo it.
_NO_NETWORK_PRELUDE = """\
import socket as _tb_socket, _socket as _tb__socket
def _tb_no_network(*_a, **_k):
    raise OSError("network access is disabled during grading")
class _TbNoSocket(_tb_socket.socket):
    def __init__(self, *_a, **_k):
        _tb_no_network()
_tb_socket.socket = _TbNoSocket
_tb__socket.socket = _TbNoSocket
_tb_socket.create_connection = _tb_no_network
_tb_socket.getaddrinfo = _tb_no_network
_tb_socket.socketpair = _tb_no_network
del _TbNoSocket
"""


def extract_code(completion: str) -> str:
    """Return the code of a completion.

    The content of the first fenced code block if there is one, otherwise the
    completion unchanged (a raw continuation of the prompt). No stop-string
    truncation is applied: stop strings belong to the decode settings.
    """
    fence = _FENCE_RE.search(completion)
    return fence.group(1) if fence else completion


def build_program(completion: str, task: CodeTask) -> str:
    """Assemble the program :func:`grade_humaneval` runs (without the prelude)."""
    parts = [task.prompt + extract_code(completion), task.test]
    if task.entry_point is not None:
        parts.append(f"check({task.entry_point})")
    return "\n\n".join(parts) + "\n"


def _kill(proc: subprocess.Popen[bytes]) -> None:
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover - Windows
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass


def grade_humaneval(
    completion: str,
    task: CodeTask,
    *,
    allow_execution: bool = False,
    timeout: float = 10.0,
) -> Grade:
    """Grade code: pass@1 of the completion against the task's tests.

    The program is ``task.prompt + code + task.test`` followed by
    ``check(task.entry_point)`` (see :func:`build_program`). It passes when it
    exits with status 0 within ``timeout`` seconds.

    How it runs:

    - in a separate Python process (``python -I``: no user site-packages, no
      ``PYTHON*`` environment variables, current directory not on the path),
      with an environment that carries only ``PATH``;
    - with a fresh temporary directory as working directory and ``HOME``,
      removed afterwards;
    - with socket creation replaced by a function that raises, so ordinary
      network use fails;
    - in its own process group, killed as a whole when ``timeout`` expires
      (a timeout counts as a failure, ``detail="timeout"``).

    **This is not a security sandbox.** The code runs with the full
    privileges of the calling user and can read and write any file that user
    can, start processes, and undo the network guard. Grade only completions
    you would be willing to run yourself, ideally inside a disposable
    container or VM.

    Args:
        completion: decoded completion (raw continuation or fenced block).
        task: the task's prompt, tests and entry point.
        allow_execution: must be True; executing model output is opt-in.
        timeout: wall-clock limit in seconds.

    Raises:
        CodeExecutionNotAllowed: if ``allow_execution`` is not True.
    """
    if allow_execution is not True:
        raise CodeExecutionNotAllowed(
            "humaneval grading executes model output; pass allow_execution=True"
        )
    if not (timeout > 0 and math.isfinite(timeout)):
        raise ValueError(f"timeout must be a positive finite number, got {timeout}")
    code = extract_code(completion)
    program = _NO_NETWORK_PRELUDE + "\n" + build_program(completion, task)
    with tempfile.TemporaryDirectory(prefix="tb-grade-") as tmp:
        path = os.path.join(tmp, "program.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(program)
        env = {"PATH": os.environ.get("PATH", ""), "HOME": tmp, "TMPDIR": tmp}
        proc = subprocess.Popen(  # noqa: S603 - executing model output is the point
            [sys.executable, "-I", path],
            cwd=tmp,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=hasattr(os, "killpg"),
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill(proc)
            proc.wait()
            return Grade(False, code, "timeout")
        finally:
            # Children left behind by a passing or failing program.
            _kill(proc)
    if rc == 0:
        return Grade(True, code, "ok")
    return Grade(False, code, f"exit_code={rc}")


# ---------------------------------------------------------------------------
# Dispatch and per-device rows
# ---------------------------------------------------------------------------


def grade(
    task: str,
    completion: str,
    reference: Any,
    *,
    allow_code_execution: bool = False,
    timeout: float = 10.0,
) -> Grade:
    """Grade one completion with the grader for ``task`` (one of :data:`TASKS`).

    ``reference`` is what that grader takes: the answer for ``"gsm8k"``, a
    :class:`CodeTask` for ``"humaneval"``, a schema or None for ``"json"``,
    and the reference call for ``"function_call"``.
    """
    if task == "gsm8k":
        return grade_gsm8k(completion, reference)
    if task == "humaneval":
        if not isinstance(reference, CodeTask):
            raise TypeError("humaneval reference must be a CodeTask")
        return grade_humaneval(
            completion, reference, allow_execution=allow_code_execution, timeout=timeout
        )
    if task == "json":
        return grade_json(completion, reference)
    if task == "function_call":
        return grade_function_call(completion, reference)
    raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")


@dataclass(frozen=True)
class GradeRow:
    """One graded completion: one (task, prompt id, device)."""

    task: str
    prompt_id: str
    device: str
    outcome: bool
    extracted: str | None
    detail: str
    grader_version: str = GRADER_VERSION

    def to_json(self) -> str:
        """Canonical JSON line (sorted keys, no whitespace)."""
        return canonical_json(asdict(self))


@dataclass(frozen=True)
class Agreement:
    """Agreement between two devices over the same prompts."""

    device_a: str
    device_b: str
    n: int
    """Number of paired prompts."""

    n_answer_agree: int
    """Prompts where both devices extracted the same answer (``extracted``
    equal; two devices that both extract nothing count as agreeing)."""

    n_outcome_agree: int
    """Prompts where both devices have the same outcome."""

    disagree_ids: tuple[str, ...]
    """Prompt ids where the extracted answers differ, sorted."""

    @property
    def answer_agreement(self) -> float:
        """Fraction of prompts with the same extracted answer (1.0 when n == 0)."""
        return self.n_answer_agree / self.n if self.n else 1.0


@dataclass(frozen=True)
class GradeResults:
    """Rows for one task, sorted by (prompt id, device)."""

    task: str
    rows: tuple[GradeRow, ...]

    @property
    def devices(self) -> tuple[str, ...]:
        """Sorted device names present in the rows."""
        return tuple(sorted({r.device for r in self.rows}))

    def prompt_ids(self) -> list[str]:
        """Sorted prompt ids; the order of :meth:`outcome_for`."""
        return sorted({r.prompt_id for r in self.rows})

    def _by_prompt(self, device: str) -> dict[str, GradeRow]:
        if device not in self.devices:
            raise KeyError(f"unknown device {device!r}; have {list(self.devices)}")
        return {r.prompt_id: r for r in self.rows if r.device == device}

    def outcome_for(self, device: str) -> list[bool]:
        """Outcomes of ``device``, ordered by :meth:`prompt_ids` (paired)."""
        rows = self._by_prompt(device)
        return [rows[p].outcome for p in self.prompt_ids()]

    def agreement(self, device_a: str, device_b: str) -> Agreement:
        """Answer and outcome agreement between two devices."""
        a, b = self._by_prompt(device_a), self._by_prompt(device_b)
        ids = self.prompt_ids()
        diff = tuple(p for p in ids if a[p].extracted != b[p].extracted)
        same_outcome = sum(a[p].outcome == b[p].outcome for p in ids)
        return Agreement(
            device_a, device_b, len(ids), len(ids) - len(diff), same_outcome, diff
        )

    def to_jsonl(self) -> str:
        """All rows as JSON lines, in row order; byte-identical across runs."""
        return "".join(r.to_json() + "\n" for r in self.rows)

    def write_jsonl(self, path: str | os.PathLike[str]) -> None:
        """Write :meth:`to_jsonl` to ``path``."""
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(self.to_jsonl())


def grade_completions(
    task: str,
    completions: Mapping[str, Mapping[str, str]],
    references: Mapping[str, Any],
    *,
    allow_code_execution: bool = False,
    timeout: float = 10.0,
) -> GradeResults:
    """Grade the completions of several devices for one task.

    Args:
        task: one of :data:`TASKS`.
        completions: ``{device: {prompt_id: completion}}``. Every device must
            cover exactly the prompt ids in ``references``, so outcomes pair.
        references: ``{prompt_id: reference}`` in the format :func:`grade`
            takes for ``task`` (for ``"json"`` the value is the schema or None).
        allow_code_execution: required for ``"humaneval"``.
        timeout: per-completion limit for ``"humaneval"``.

    Returns:
        :class:`GradeResults` with one row per (prompt id, device).

    Raises:
        ValueError: if a device's prompt ids differ from those of ``references``.
    """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    want = set(references)
    for device, comps in completions.items():
        if set(comps) != want:
            missing = sorted(want - set(comps))
            extra = sorted(set(comps) - want)
            raise ValueError(
                f"device {device!r}: prompt ids differ from references "
                f"(missing {missing}, extra {extra})"
            )
    devices = tuple(sorted(completions))
    rows: list[GradeRow] = []
    for pid in sorted(want):
        for device in devices:
            g = grade(
                task,
                completions[device][pid],
                references[pid],
                allow_code_execution=allow_code_execution,
                timeout=timeout,
            )
            rows.append(GradeRow(task, pid, device, g.outcome, g.extracted, g.detail))
    return GradeResults(task, tuple(rows))


def rows_from_jsonl(lines: Iterable[str]) -> list[GradeRow]:
    """Read rows written by :meth:`GradeResults.to_jsonl`."""
    return [GradeRow(**json.loads(line)) for line in lines if line.strip()]
