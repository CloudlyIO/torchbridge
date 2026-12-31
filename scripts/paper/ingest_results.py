#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Flatten the per-run trace JSON into one CSV with a row per measured step.

Each trace file written by ``tb-validate --compare A B --trace`` holds one run:
one model, one dtype, one comparison, ``steps`` measurements. This script walks a
results directory, keeps the files that are traces, and writes one row per entry
of ``step_results``. The JSON stays the source of truth; the CSV is derived and
can be regenerated at any time::

    python scripts/paper/ingest_results.py results/ -o results/master.csv

**A value the source file does not contain is left blank.** It is never
inferred: not from the file name, not from a notes file next to it, and not from
what the code did when the file was written. A column of blanks is the honest
record of what a run did not save, and it is what makes the gap visible.

Choices made for the columns the file shapes do not settle on their own:

- ``device_sku``, ``torch_version`` and ``cuda_or_xla_version`` describe the
  *accelerator* side of the comparison, ``cpu_model``, ``cpu_threads`` and
  ``blas_build`` the CPU reference side. The accelerator side is the one side
  whose recorded device type (or, if the env was not saved, backend name) is not
  ``cpu``. When neither or both sides qualify, a value is written only if both
  sides recorded the same one.
- ``d_abs`` is copied only from a step's own ``d_abs`` key. The legacy
  ``max_diff`` is computed in fp32 after ``.float()``; copying it would put an
  fp32-computed number and an fp64-computed one under one name.
- ``d_ulp`` holds ``d_ulp_at_max``: the difference in ULPs of the largest logit,
  the one of the three ULP metrics that is on the scale of the logits that pick
  the token.
- Fields the JSON carries but the column list does not (``cosine_sim``,
  ``within_tolerance``, ``cumulative_amplification``, ``atol``,
  ``model_fingerprint``) are not copied. They stay in the JSON, which
  ``raw_trace_path`` points to.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

try:
    from scripts.paper.build_tables import _REQUIRED_TRACE_KEYS
except ImportError:  # run as a file: scripts/paper is on sys.path, not the root
    from build_tables import _REQUIRED_TRACE_KEYS  # type: ignore[no-redef]

COLUMNS = (
    "run_id",
    "date",
    "torchbridge_version",
    "torch_version",
    "cuda_or_xla_version",
    "device_sku",
    "cpu_model",
    "cpu_threads",
    "blas_build",
    "model",
    "model_revision",
    "dtype",
    "decode_mode",
    "reference_token_source",
    "prompt_id",
    "prompt_hash",
    "step",
    "d_abs",
    "d_rel",
    "d_ulp",
    "kl",
    "top1_agree",
    "token_A",
    "token_B",
    "logit_max_abs",
    "attn_implementation",
    "matmul_precision",
    "tf32",
    "raw_trace_path",
)

# Per-step metric columns and the step_results key each is copied from. Named
# after the metrics #126 defines; a step that lacks the key leaves the cell blank.
_STEP_METRICS = {
    "d_abs": "d_abs",
    "d_rel": "d_rel",
    "d_ulp": "d_ulp_at_max",
    "kl": "kl",
    "top1_agree": "top1_agree",
    "token_A": "token_A",
    "token_B": "token_B",
    "logit_max_abs": "logit_max_abs",
}


def load_trace(path: str | Path) -> dict[str, Any] | None:
    """Read one trace file, or None if it is not a trace.

    Uses the same key check as ``build_tables.load_result``, so the two scripts
    agree on which files are traces.
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if not all(k in data for k in _REQUIRED_TRACE_KEYS):
        return None
    return data


def _env(data: dict[str, Any], side: str) -> dict[str, Any]:
    env = data.get(f"env_{side}")
    return env if isinstance(env, dict) else {}


def _is_cpu(data: dict[str, Any], side: str) -> bool | None:
    """Whether a side ran on the CPU, from what the file says, or None."""
    device_type = _env(data, side).get("device_type")
    if device_type:
        return str(device_type) == "cpu"
    backend = data.get(f"backend_{side}")
    if backend:
        return str(backend) == "cpu"
    return None


def _accelerator_and_cpu_sides(data: dict[str, Any]) -> tuple[str | None, str | None]:
    """(accelerator side, CPU side) as ``"a"``/``"b"``, None where not unique."""
    a_cpu, b_cpu = _is_cpu(data, "a"), _is_cpu(data, "b")
    if a_cpu is False and b_cpu is True:
        return "a", "b"
    if a_cpu is True and b_cpu is False:
        return "b", "a"
    return None, None


def _side_value(data: dict[str, Any], side: str | None, *keys: str) -> Any:
    """First of ``keys`` the side's env records.

    With no unique side, a value is returned only when both sides record the
    same one — picking either would be a guess about which side was meant.
    """

    def first(env: dict[str, Any]) -> Any:
        for key in keys:
            if env.get(key) not in (None, ""):
                return env[key]
        return None

    if side is not None:
        return first(_env(data, side))
    a, b = first(_env(data, "a")), first(_env(data, "b"))
    return a if a is not None and a == b else None


def _decode_mode(data: dict[str, Any]) -> str | None:
    """The recorded ``autoregressive`` flag as a mode name.

    Only the flag is restated. That the token was the greedy argmax is how the
    code works, not something the file says, so it is not written here.
    """
    flag = data.get("autoregressive")
    if flag is True:
        return "autoregressive"
    if flag is False:
        return "fixed_input"
    return None


def trace_rows(
    data: dict[str, Any], run_id: str, raw_trace_path: str
) -> list[dict[str, Any]]:
    """One row per ``step_results`` entry of a loaded trace."""
    # The CPU side is identified too, but no writer records a CPU-side field
    # (cpu_model, cpu_threads, blas_build) yet, so it has nothing to fill.
    accel, _cpu = _accelerator_and_cpu_sides(data)
    input_record = data.get("input")
    prompt_hash = (
        input_record.get("fingerprint") if isinstance(input_record, dict) else None
    )
    run = {
        "run_id": run_id,
        "torch_version": _side_value(data, accel, "torch"),
        "cuda_or_xla_version": _side_value(data, accel, "hip", "torch_xla"),
        "device_sku": _side_value(data, accel, "device", "xla_hw"),
        "model": data.get("model"),
        "dtype": data.get("dtype"),
        "decode_mode": _decode_mode(data),
        "prompt_hash": prompt_hash,
        "raw_trace_path": raw_trace_path,
    }

    rows = []
    for entry in data.get("step_results") or []:
        if not isinstance(entry, dict):
            continue
        row = dict.fromkeys(COLUMNS)
        row.update(run)
        row["step"] = entry.get("step")
        for column, key in _STEP_METRICS.items():
            row[column] = entry.get(key)
        rows.append(row)
    return rows


def _sort_key(row: dict[str, Any]) -> tuple[str, bool, int]:
    step = row["step"]
    has_step = isinstance(step, int) and not isinstance(step, bool)
    return (row["run_id"], not has_step, step if has_step else 0)


def collect_rows(root: str | Path) -> list[dict[str, Any]]:
    """Rows for every trace under ``root``, sorted by ``(run_id, step)``.

    ``run_id`` is the file's path relative to ``root``; ``raw_trace_path`` is
    the same path with ``root``'s own name in front, so that ingesting
    ``results/`` gives ``results/paper1/...`` from any working directory.
    """
    root = Path(root)
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.json")):
        data = load_trace(path)
        if data is None:
            continue
        rel = path.relative_to(root).as_posix()
        raw = (Path(root.resolve().name) / rel).as_posix()
        rows.extend(trace_rows(data, run_id=rel, raw_trace_path=raw))
    rows.sort(key=_sort_key)
    return rows


def _cell(value: Any) -> str:
    """CSV text for one value. Absent is blank; floats round-trip exactly."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else str(value)
    return str(value)


def render_csv(rows: list[dict[str, Any]]) -> str:
    """The CSV text: header plus rows, ``\\n`` line endings, byte-stable."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(COLUMNS)
    for row in rows:
        writer.writerow([_cell(row.get(c)) for c in COLUMNS])
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "root",
        nargs="?",
        default="results",
        help="directory searched recursively for trace JSON (default: results)",
    )
    parser.add_argument("-o", "--output", help="write the CSV here instead of stdout")
    args = parser.parse_args(argv)

    rows = collect_rows(args.root)
    text = render_csv(rows)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, newline="")
        print(f"Wrote {len(rows)} row(s) to {args.output}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
