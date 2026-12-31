"""
Unit tests for scripts/paper/ingest_results.py.

Flattens the per-run trace JSON into ``results/master.csv``, one row per
measured step. The rule the tests guard hardest: a value the source file does
not contain is a blank cell, never a default and never a guess.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
from scripts.paper.build_tables import collect_rows as table_rows
from scripts.paper.ingest_results import (
    COLUMNS,
    collect_rows,
    load_trace,
    main,
    render_csv,
    trace_rows,
)

EXPECTED_COLUMNS = (
    "run_id, date, torchbridge_version, torch_version, cuda_or_xla_version, "
    "device_sku, cpu_model, cpu_threads, blas_build, model, model_revision, dtype, "
    "decode_mode, reference_token_source, prompt_id, prompt_hash, step, d_abs, "
    "d_rel, d_ulp, kl, top1_agree, token_A, token_B, logit_max_abs, "
    "attn_implementation, matmul_precision, tf32, raw_trace_path"
).split(", ")


def _legacy(**over):
    """The shape of the committed A10G traces (released 0.5.95)."""
    d = {
        "backend_a": "cuda",
        "backend_b": "cpu",
        "steps": 2,
        "dtype": "float32",
        "autoregressive": True,
        "first_divergence_step": None,
        "max_amplification": 1.5,
        "final_passed": True,
        "model": "Qwen/Qwen3-0.6B",
        "step_results": [
            {
                "step": 1,
                "max_diff": 1e-5,
                "cosine_sim": 1.0,
                "within_tolerance": True,
                "cumulative_amplification": 1.0,
            },
            {
                "step": 2,
                "max_diff": 1.5e-5,
                "cosine_sim": 1.0,
                "within_tolerance": True,
                "cumulative_amplification": 1.5,
            },
        ],
    }
    d.update(over)
    return d


def _current(**over):
    """The shape ``TraceValidationResult.to_dict()`` writes today, plus ``model``."""
    d = _legacy(
        model_family="decoder-small",
        atol=1e-4,
        atol_source="tolerance_db",
        rtol=0.0,
        tolerance_rule="abs",
        input={
            "shape": [1, 8],
            "dtype": "torch.int64",
            "unique_values": 1,
            "synthetic": True,
            "fingerprint": "0123456789abcdef",
        },
        env_a={
            "torch": "2.15.0",
            "platform": "Linux-x86_64",
            "device_type": "cuda",
            "device": "NVIDIA A10G",
            "vendor": "cuda",
            "model_fingerprint": "feedface",
        },
        env_b={
            "torch": "2.15.0",
            "platform": "Linux-x86_64",
            "device_type": "cpu",
            "device": "cpu",
            "model_fingerprint": "feedface",
        },
    )
    d.update(over)
    return d


def _write(directory: Path, name: str, payload) -> Path:
    p = directory / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload))
    return p


def _parse(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


class TestSchema:
    def test_columns_match_the_issue_exactly_and_in_order(self):
        assert list(COLUMNS) == EXPECTED_COLUMNS

    def test_header_is_the_column_list(self):
        assert render_csv([]).splitlines() == [",".join(EXPECTED_COLUMNS)]

    def test_every_row_has_every_column(self, tmp_path):
        _write(tmp_path, "a.json", _current())
        for row in collect_rows(tmp_path):
            assert tuple(row) == COLUMNS


class TestOneRowPerStep:
    def test_row_count_is_number_of_step_results(self, tmp_path):
        _write(tmp_path, "a.json", _legacy())
        _write(tmp_path, "b.json", _legacy(dtype="bfloat16"))
        assert len(collect_rows(tmp_path)) == 4

    def test_trace_without_steps_gives_no_rows(self, tmp_path):
        _write(tmp_path, "a.json", _legacy(step_results=[]))
        assert collect_rows(tmp_path) == []

    def test_non_dict_step_entries_are_skipped(self, tmp_path):
        data = _legacy()
        data["step_results"].append("garbage")
        _write(tmp_path, "a.json", data)
        assert [r["step"] for r in collect_rows(tmp_path)] == [1, 2]


class TestNonTracesAreSkipped:
    def test_validation_report_is_skipped(self, tmp_path):
        _write(tmp_path, "report.json", {"summary": {"passed": 3}})
        assert collect_rows(tmp_path) == []

    def test_list_json_is_skipped(self, tmp_path):
        _write(tmp_path, "list.json", [1, 2, 3])
        assert collect_rows(tmp_path) == []

    def test_broken_json_is_skipped(self, tmp_path):
        (tmp_path / "bad.json").write_text("{not json")
        assert load_trace(tmp_path / "bad.json") is None
        assert collect_rows(tmp_path) == []

    def test_non_json_files_are_ignored(self, tmp_path):
        (tmp_path / "notes.txt").write_text(json.dumps(_legacy()))
        assert collect_rows(tmp_path) == []

    def test_agrees_with_build_tables_on_what_is_a_trace(self, tmp_path):
        _write(tmp_path, "a.json", _legacy())
        _write(tmp_path, "b.json", _current(dtype="float16"))
        _write(tmp_path, "report.json", {"backend_a": "cuda"})
        runs = {r["run_id"] for r in collect_rows(tmp_path)}
        assert runs == {r["file"] for r in table_rows(tmp_path)}


class TestBlankIsNeverGuessed:
    """A missing key is an empty cell, never a default or an inference."""

    def test_legacy_file_fills_only_what_it_carries(self, tmp_path):
        _write(tmp_path, "paper1/qwen_cuda_a10g_vs_cpu_float32.json", _legacy())
        text = render_csv(collect_rows(tmp_path))
        row = _parse(text)[0]
        filled = {k for k, v in row.items() if v != ""}
        assert filled == {
            "run_id",
            "model",
            "dtype",
            "decode_mode",
            "step",
            "raw_trace_path",
        }

    def test_device_is_not_read_from_the_file_name(self, tmp_path):
        _write(tmp_path, "qwen_cuda_a10g_vs_cpu.json", _legacy())
        row = collect_rows(tmp_path)[0]
        assert row["device_sku"] is None

    def test_notes_file_next_to_trace_is_not_read(self, tmp_path):
        _write(tmp_path, "t.json", _legacy())
        (tmp_path / "notes.txt").write_text("date: 2026-01-01\ntorch 2.15\n")
        row = collect_rows(tmp_path)[0]
        assert row["date"] is None and row["torch_version"] is None

    def test_max_diff_is_not_copied_into_d_abs(self, tmp_path):
        _write(tmp_path, "t.json", _legacy())
        assert all(r["d_abs"] is None for r in collect_rows(tmp_path))

    def test_missing_model_and_dtype_are_blank(self, tmp_path):
        data = _legacy()
        del data["model"]
        _write(tmp_path, "t.json", data)
        cells = _parse(render_csv(collect_rows(tmp_path)))[0]
        assert cells["model"] == ""

    def test_missing_autoregressive_flag_is_blank_not_fixed_input(self, tmp_path):
        data = _legacy()
        del data["autoregressive"]
        _write(tmp_path, "t.json", data)
        assert collect_rows(tmp_path)[0]["decode_mode"] is None

    def test_missing_step_number_is_blank(self, tmp_path):
        data = _legacy()
        del data["step_results"][0]["step"]
        _write(tmp_path, "t.json", data)
        cells = _parse(render_csv(collect_rows(tmp_path)))
        assert [c["step"] for c in cells] == ["2", ""]

    def test_never_recorded_columns_stay_blank_for_current_writer(self, tmp_path):
        _write(tmp_path, "t.json", _current())
        row = collect_rows(tmp_path)[0]
        for col in (
            "date",
            "torchbridge_version",
            "cpu_model",
            "cpu_threads",
            "blas_build",
            "model_revision",
            "reference_token_source",
            "prompt_id",
            "attn_implementation",
            "matmul_precision",
            "tf32",
        ):
            assert row[col] is None, col


class TestCurrentWriterFields:
    def test_env_and_input_fields_are_mapped(self, tmp_path):
        _write(tmp_path, "t.json", _current())
        row = collect_rows(tmp_path)[0]
        assert row["torch_version"] == "2.15.0"
        assert row["device_sku"] == "NVIDIA A10G"
        assert row["prompt_hash"] == "0123456789abcdef"
        assert row["cuda_or_xla_version"] is None  # torch.version.cuda is not captured

    def test_accelerator_side_is_found_when_it_is_backend_b(self, tmp_path):
        d = _current()
        d["env_a"], d["env_b"] = d["env_b"], d["env_a"]
        d["backend_a"], d["backend_b"] = "cpu", "cuda"
        _write(tmp_path, "t.json", d)
        assert collect_rows(tmp_path)[0]["device_sku"] == "NVIDIA A10G"

    def test_rocm_hip_version_fills_cuda_or_xla_version(self, tmp_path):
        d = _current()
        d["env_a"].update(device="AMD Instinct MI300X", vendor="rocm", hip="6.2")
        _write(tmp_path, "t.json", d)
        row = collect_rows(tmp_path)[0]
        assert row["cuda_or_xla_version"] == "6.2"
        assert row["device_sku"] == "AMD Instinct MI300X"

    def test_xla_side_uses_xla_hw_and_torch_xla(self, tmp_path):
        d = _current(backend_a="xla")
        d["env_a"] = {
            "torch": "2.15.0",
            "device_type": "xla",
            "pjrt_device": "TPU",
            "xla_hw": "TPU",
            "torch_xla": "2.15.0+xla",
        }
        _write(tmp_path, "t.json", d)
        row = collect_rows(tmp_path)[0]
        assert row["device_sku"] == "TPU"
        assert row["cuda_or_xla_version"] == "2.15.0+xla"

    def test_cpu_side_values_never_fill_accelerator_columns(self, tmp_path):
        d = _current()
        d["env_a"] = {"device_type": "cuda"}  # accelerator recorded nothing
        _write(tmp_path, "t.json", d)
        row = collect_rows(tmp_path)[0]
        assert row["torch_version"] is None
        assert row["device_sku"] is None

    def test_two_accelerators_disagreeing_leave_blank(self, tmp_path):
        d = _current(backend_b="xla")
        d["env_b"] = {"torch": "2.16.0", "device_type": "xla", "xla_hw": "TPU"}
        _write(tmp_path, "t.json", d)
        row = collect_rows(tmp_path)[0]
        assert row["torch_version"] is None
        assert row["device_sku"] is None

    def test_two_accelerators_agreeing_fill(self, tmp_path):
        d = _current(backend_b="cuda")
        d["env_b"] = dict(d["env_a"])
        _write(tmp_path, "t.json", d)
        assert collect_rows(tmp_path)[0]["torch_version"] == "2.15.0"

    def test_backend_name_identifies_sides_when_env_absent(self):
        rows = trace_rows(_legacy(), run_id="r", raw_trace_path="p")
        assert rows[0]["torch_version"] is None  # no env at all: nothing to fill

    def test_decode_mode_restates_the_flag(self, tmp_path):
        _write(tmp_path, "a.json", _legacy(autoregressive=True))
        _write(tmp_path, "b.json", _legacy(autoregressive=False))
        modes = {r["run_id"]: r["decode_mode"] for r in collect_rows(tmp_path)}
        assert modes == {"a.json": "autoregressive", "b.json": "fixed_input"}


class TestStepMetrics:
    def test_metric_keys_are_copied_when_present(self, tmp_path):
        d = _current()
        d["step_results"][0].update(
            d_abs=0.25,
            d_rel=0.01,
            d_ulp_max=900.0,
            d_ulp_median=3.0,
            d_ulp_at_max=2.0,
            kl=1e-6,
            top1_agree=False,
            token_A=42,
            token_B=7,
            logit_max_abs=31.5,
        )
        _write(tmp_path, "t.json", d)
        cells = _parse(render_csv(collect_rows(tmp_path)))[0]
        assert cells["d_abs"] == "0.25"
        assert cells["d_rel"] == "0.01"
        assert cells["d_ulp"] == "2.0"  # d_ulp_at_max, not d_ulp_max
        assert cells["kl"] == "1e-06"
        assert cells["top1_agree"] == "False"
        assert cells["token_A"] == "42"
        assert cells["token_B"] == "7"
        assert cells["logit_max_abs"] == "31.5"

    def test_floats_round_trip_exactly(self, tmp_path):
        v = 0.1 + 0.2  # 0.30000000000000004, lossy under %g
        d = _current()
        d["step_results"][0]["d_abs"] = v
        _write(tmp_path, "t.json", d)
        cells = _parse(render_csv(collect_rows(tmp_path)))[0]
        assert float(cells["d_abs"]) == v


class TestDeterminism:
    def test_sorted_by_run_id_then_numeric_step(self, tmp_path):
        steps = [{"step": s, "max_diff": 0.0, "cosine_sim": 1.0} for s in (10, 2, 1)]
        _write(tmp_path, "b.json", _legacy(step_results=steps))
        _write(tmp_path, "a/z.json", _legacy())
        keys = [(r["run_id"], r["step"]) for r in collect_rows(tmp_path)]
        assert keys == [
            ("a/z.json", 1),
            ("a/z.json", 2),
            ("b.json", 1),
            ("b.json", 2),
            ("b.json", 10),
        ]

    def test_run_id_is_relative_and_raw_path_carries_root_name(self, tmp_path):
        root = tmp_path / "results"
        _write(root, "paper1/t.json", _legacy())
        row = collect_rows(root)[0]
        assert row["run_id"] == "paper1/t.json"
        assert row["raw_trace_path"] == "results/paper1/t.json"

    def test_output_is_identical_from_any_working_directory(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / "results"
        _write(root, "paper1/t.json", _current())
        a = render_csv(collect_rows(root))
        monkeypatch.chdir(tmp_path)
        b = render_csv(collect_rows("results"))
        assert a == b

    def test_unix_line_endings(self, tmp_path):
        _write(tmp_path, "t.json", _legacy())
        assert "\r" not in render_csv(collect_rows(tmp_path))

    def test_cli_writes_the_same_bytes_as_render(self, tmp_path, capsys):
        root = tmp_path / "results"
        _write(root, "paper1/t.json", _current())
        out = tmp_path / "out" / "master.csv"
        assert main([str(root), "-o", str(out)]) == 0
        assert out.read_bytes() == render_csv(collect_rows(root)).encode()
        assert "Wrote 2 row(s)" in capsys.readouterr().out


RESULTS_ROOT = Path("results")
MASTER_CSV = RESULTS_ROOT / "master.csv"


@pytest.mark.skipif(not MASTER_CSV.is_file(), reason="results/master.csv not present")
class TestCommittedMasterCsv:
    def test_committed_csv_is_regenerated_byte_for_byte(self):
        """The CSV cannot go stale: it must equal a fresh ingestion."""
        assert (
            MASTER_CSV.read_bytes() == render_csv(collect_rows(RESULTS_ROOT)).encode()
        )

    def test_every_committed_trace_contributes_its_steps(self):
        rows = _parse(MASTER_CSV.read_text())
        expected = 0
        for f in RESULTS_ROOT.rglob("*.json"):
            data = load_trace(f)
            if data is not None:
                expected += len(data.get("step_results") or [])
        assert len(rows) == expected

    def test_a10g_traces_are_present_with_their_dtypes(self):
        rows = _parse(MASTER_CSV.read_text())
        a10g = {r["dtype"] for r in rows if "a10g" in r["run_id"]}
        assert {"bfloat16", "float16", "float32"} <= a10g
