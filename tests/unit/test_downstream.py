# SPDX-License-Identifier: Apache-2.0
"""Tests for torchbridge.testing.downstream (per-prompt task graders)."""

from __future__ import annotations

import sys
import time

import pytest

from torchbridge.testing.downstream import (
    GRADER_VERSION,
    CodeExecutionNotAllowed,
    CodeTask,
    GradeResults,
    GradeRow,
    build_program,
    canonical_json,
    extract_final_answer,
    extract_json,
    grade,
    grade_completions,
    grade_function_call,
    grade_gsm8k,
    grade_humaneval,
    grade_json,
    normalize_number,
    parse_function_call,
    rows_from_jsonl,
    validate_schema,
)

# ---------------------------------------------------------------------------
# GSM8K
# ---------------------------------------------------------------------------


class TestNormalizeNumber:
    @pytest.mark.parametrize(
        ("text", "want"),
        [
            ("1,000", "1000"),
            ("1000", "1000"),
            ("72.0", "72"),
            ("72.00", "72"),
            ("72.50", "72.5"),
            ("0.5", "0.5"),
            ("007", "7"),
            ("-0", "0"),
            ("-0.0", "0"),
            ("+3", "3"),
            ("-12,345.60", "-12345.6"),
            (" 42 ", "42"),
        ],
    )
    def test_values(self, text, want):
        assert normalize_number(text) == want

    @pytest.mark.parametrize("bad", ["", "abc", "1e3", "1.2.3", "--1", "."])
    def test_rejects_non_numbers(self, bad):
        with pytest.raises(ValueError):
            normalize_number(bad)


class TestExtractFinalAnswer:
    def test_hash_marker(self):
        assert extract_final_answer("She has 3 + 4 = 7 apples.\n#### 7") == "7"

    def test_answer_is_marker(self):
        assert extract_final_answer("So in total The answer is 42.") == "42"

    def test_answer_is_case_insensitive(self):
        assert extract_final_answer("the answer is: $18") == "18"

    def test_no_marker(self):
        assert extract_final_answer("3 + 4 = 7, so 7 apples.") is None

    def test_marker_without_number(self):
        assert extract_final_answer("#### seven") is None

    def test_several_numbers_uses_number_after_last_marker(self):
        text = (
            "First 12 then 30. The answer is 5. Wait, recompute. #### 6 apples, not 9."
        )
        assert extract_final_answer(text) == "6"

    def test_numbers_before_marker_ignored(self):
        assert extract_final_answer("100 200 300 #### 4") == "4"

    def test_commas(self):
        assert extract_final_answer("#### 1,000") == "1000"

    def test_trailing_point_zero_and_full_stop(self):
        assert extract_final_answer("The answer is 72.0.") == "72"

    def test_negative_and_bold(self):
        assert extract_final_answer("The answer is **-15**") == "-15"


class TestGradeGsm8k:
    def test_correct(self):
        g = grade_gsm8k("#### 1,000", "1000")
        assert (g.outcome, g.extracted, g.detail) == (True, "1000", "ok")

    def test_comma_in_reference(self):
        assert grade_gsm8k("The answer is 1000", "1,000").outcome

    def test_int_reference(self):
        assert grade_gsm8k("#### 72.0", 72).outcome

    def test_full_solution_reference(self):
        assert grade_gsm8k("#### 72", "48 + 24 = 72\n#### 72").outcome

    def test_wrong(self):
        g = grade_gsm8k("#### 71", "72")
        assert (g.outcome, g.extracted, g.detail) == (False, "71", "wrong_answer")

    def test_no_marker_is_failure(self):
        g = grade_gsm8k("the result is 72", "72")
        assert (g.outcome, g.extracted, g.detail) == (False, None, "no_marker")

    def test_float_reference_refused(self):
        with pytest.raises(TypeError):
            grade_gsm8k("#### 72", 72.0)  # type: ignore[arg-type]

    def test_bool_reference_refused(self):
        with pytest.raises(TypeError):
            grade_gsm8k("#### 1", True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


class TestExtractJson:
    def test_plain(self):
        assert extract_json('{"a": 1}') == ({"a": 1}, "ok")

    def test_trailing_text_after_json(self):
        assert extract_json('Here: {"a": [1, 2]} hope that helps {') == (
            {"a": [1, 2]},
            "ok",
        )

    def test_fenced_block(self):
        text = 'Sure.\n```json\n{"b": true}\n```\nand {"c": 2}'
        assert extract_json(text) == ({"b": True}, "ok")

    def test_array(self):
        assert extract_json("result: [1, 2, 3]") == ([1, 2, 3], "ok")

    def test_no_json(self):
        assert extract_json("no braces here") == (None, "no_json")

    def test_invalid(self):
        assert extract_json("{'a': 1}") == (None, "invalid_json")

    def test_invalid_outer_not_masked_by_valid_inner(self):
        # The first value is broken; a valid nested object must not be used.
        assert extract_json('{"a": {"b": 1}')[1] == "invalid_json"

    def test_nan_rejected(self):
        assert extract_json('{"a": NaN}') == (None, "invalid_json")


class TestValidateSchema:
    SCHEMA = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "temp": {"type": "number"},
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
            "unit": {"enum": ["C", "F"]},
        },
        "required": ["city", "temp"],
        "additionalProperties": False,
    }

    def test_valid(self):
        assert (
            validate_schema({"city": "Paris", "temp": 21.5, "unit": "C"}, self.SCHEMA)
            is None
        )

    def test_missing_required(self):
        assert "missing required property 'temp'" in validate_schema(
            {"city": "x"}, self.SCHEMA
        )

    def test_wrong_type(self):
        assert validate_schema({"city": 3, "temp": 1}, self.SCHEMA) is not None

    def test_bool_is_not_number(self):
        assert validate_schema({"city": "x", "temp": True}, self.SCHEMA) is not None

    def test_additional_property(self):
        assert "additional property" in validate_schema(
            {"city": "x", "temp": 1, "extra": 0}, self.SCHEMA
        )

    def test_items_and_max_items(self):
        assert validate_schema({"city": "x", "temp": 1, "tags": ["a", 2]}, self.SCHEMA)
        assert validate_schema(
            {"city": "x", "temp": 1, "tags": ["a", "b", "c"]}, self.SCHEMA
        )

    def test_enum(self):
        assert validate_schema({"city": "x", "temp": 1, "unit": "K"}, self.SCHEMA)

    def test_integer_accepts_integral_float(self):
        assert validate_schema(3.0, {"type": "integer"}) is None
        assert validate_schema(3.5, {"type": "integer"}) is not None

    def test_const_and_type_list(self):
        assert validate_schema(None, {"type": ["string", "null"]}) is None
        assert validate_schema(1, {"const": 1}) is None
        assert validate_schema(2, {"const": 1}) is not None

    def test_unsupported_keyword_raises(self):
        with pytest.raises(ValueError, match="pattern"):
            validate_schema("x", {"type": "string", "pattern": "^x$"})


class TestGradeJson:
    def test_valid_no_schema(self):
        g = grade_json('{"b": 1, "a": 2} trailing')
        assert (g.outcome, g.extracted, g.detail) == (True, '{"a":2,"b":1}', "ok")

    def test_invalid(self):
        g = grade_json('{"a": }')
        assert (g.outcome, g.extracted) == (False, None)

    def test_schema_fail_keeps_extracted(self):
        g = grade_json(
            '{"a": "x"}', {"type": "object", "properties": {"a": {"type": "integer"}}}
        )
        assert not g.outcome
        assert g.extracted == '{"a":"x"}'
        assert g.detail.startswith("schema: $.a")

    def test_key_order_does_not_change_extracted(self):
        assert (
            grade_json('{"a":1,"b":2}').extracted
            == grade_json('{ "b": 2, "a": 1 }').extracted
        )


# ---------------------------------------------------------------------------
# Function calling
# ---------------------------------------------------------------------------


class TestFunctionCall:
    REF = {"name": "search", "arguments": {"query": "Paris", "limit": 5}}

    def test_exact(self):
        g = grade_function_call(
            '{"name": "search", "arguments": {"query": "Paris", "limit": 5}}', self.REF
        )
        assert g.outcome and g.extracted == 'search({"limit":5,"query":"Paris"})'

    def test_different_key_order_matches(self):
        text = '<tool_call>\n{"arguments": {"limit": 5, "query": "Paris"}, "name": "search"}\n</tool_call>'
        assert grade_function_call(text, self.REF).outcome

    def test_case_change_in_argument_fails(self):
        g = grade_function_call(
            '{"name": "search", "arguments": {"query": "paris", "limit": 5}}', self.REF
        )
        assert (g.outcome, g.detail) == (False, "wrong_arguments")

    def test_int_vs_float_differs(self):
        g = grade_function_call(
            '{"name": "search", "arguments": {"query": "Paris", "limit": 5.0}}',
            self.REF,
        )
        assert not g.outcome

    def test_wrong_name(self):
        g = grade_function_call(
            '{"name": "lookup", "arguments": {"query": "Paris", "limit": 5}}', self.REF
        )
        assert (g.outcome, g.detail) == (False, "wrong_name")

    def test_arguments_as_json_string(self):
        text = '{"function": {"name": "search", "arguments": "{\\"limit\\": 5, \\"query\\": \\"Paris\\"}"}}'
        assert grade_function_call(text, self.REF).outcome

    def test_parameters_key_and_list(self):
        text = 'Calling: [{"name": "search", "parameters": {"query": "Paris", "limit": 5}}]'
        assert grade_function_call(text, self.REF).outcome

    def test_string_reference(self):
        assert grade_function_call(
            '{"name": "f", "arguments": {}}', '{"name": "f", "arguments": {}}'
        ).outcome

    def test_no_call(self):
        g = grade_function_call("I cannot call tools.", self.REF)
        assert (g.outcome, g.extracted, g.detail) == (False, None, "no_call")

    def test_bad_reference_raises(self):
        with pytest.raises(ValueError):
            grade_function_call("{}", {"arguments": {}})

    def test_parse_rejects_non_object_arguments(self):
        assert parse_function_call('{"name": "f", "arguments": [1]}') is None


# ---------------------------------------------------------------------------
# Code (HumanEval-style)
# ---------------------------------------------------------------------------

ADD_TASK = CodeTask(
    prompt='def add(a, b):\n    """Return a + b."""\n',
    test="def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
    entry_point="add",
)


class TestCodeGrader:
    def test_requires_opt_in(self):
        with pytest.raises(CodeExecutionNotAllowed):
            grade_humaneval("    return a + b\n", ADD_TASK)

    def test_truthy_non_bool_is_not_opt_in(self):
        with pytest.raises(CodeExecutionNotAllowed):
            grade_humaneval("    return a + b\n", ADD_TASK, allow_execution=1)  # type: ignore[arg-type]

    def test_dispatch_requires_opt_in(self):
        with pytest.raises(CodeExecutionNotAllowed):
            grade("humaneval", "    return a + b\n", ADD_TASK)

    def test_pass(self):
        g = grade_humaneval("    return a + b\n", ADD_TASK, allow_execution=True)
        assert (g.outcome, g.detail) == (True, "ok")

    def test_fenced_full_function_passes(self):
        text = "Here you go:\n```python\ndef add(a, b):\n    return b + a\n```\n"
        assert grade_humaneval(text, ADD_TASK, allow_execution=True).outcome

    def test_wrong_code_fails(self):
        g = grade_humaneval("    return a - b\n", ADD_TASK, allow_execution=True)
        assert (g.outcome, g.detail) == (False, "exit_code=1")

    def test_syntax_error_fails(self):
        assert not grade_humaneval(
            "    return a +\n", ADD_TASK, allow_execution=True
        ).outcome

    def test_infinite_loop_stopped_by_timeout(self):
        t0 = time.monotonic()
        g = grade_humaneval(
            "    while True:\n        pass\n",
            ADD_TASK,
            allow_execution=True,
            timeout=1.0,
        )
        assert (g.outcome, g.detail) == (False, "timeout")
        assert time.monotonic() - t0 < 10

    def test_network_socket_fails(self):
        code = (
            "    import socket\n"
            "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "    return a + b\n"
        )
        g = grade_humaneval(code, ADD_TASK, allow_execution=True)
        assert (g.outcome, g.detail) == (False, "exit_code=1")

    def test_create_connection_fails(self):
        code = "    import socket\n    socket.create_connection(('127.0.0.1', 9))\n    return a + b\n"
        assert not grade_humaneval(code, ADD_TASK, allow_execution=True).outcome

    def test_runs_in_isolated_temp_dir(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        code = (
            "    import os\n"
            "    assert os.path.basename(os.getcwd()).startswith('tb-grade-')\n"
            "    assert set(os.listdir('.')) <= {'program.py', 'left_behind.txt'}\n"
            "    open('left_behind.txt', 'w').write('x')\n"
            "    return a + b\n"
        )
        assert grade_humaneval(code, ADD_TASK, allow_execution=True).outcome
        assert list(tmp_path.iterdir()) == []

    def test_environment_not_inherited(self, monkeypatch):
        monkeypatch.setenv("TB_SECRET_FOR_TEST", "1")
        code = "    import os\n    assert 'TB_SECRET_FOR_TEST' not in os.environ\n    return a + b\n"
        assert grade_humaneval(code, ADD_TASK, allow_execution=True).outcome

    def test_without_entry_point_runs_test_as_is(self):
        task = CodeTask(test="assert f() == 1\n")
        assert grade_humaneval(
            "def f():\n    return 1\n", task, allow_execution=True
        ).outcome
        assert not grade_humaneval(
            "def f():\n    return 2\n", task, allow_execution=True
        ).outcome

    def test_build_program(self):
        prog = build_program("    return a + b\n", ADD_TASK)
        assert prog.startswith(ADD_TASK.prompt + "    return a + b\n")
        assert prog.rstrip().endswith("check(add)")

    @pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan")])
    def test_bad_timeout(self, bad):
        with pytest.raises(ValueError):
            grade_humaneval(
                "    return a + b\n", ADD_TASK, allow_execution=True, timeout=bad
            )

    def test_extracted_is_code(self):
        g = grade_humaneval("    return a + b\n", ADD_TASK, allow_execution=True)
        assert g.extracted == "    return a + b\n"


# ---------------------------------------------------------------------------
# Rows, pairing and agreement
# ---------------------------------------------------------------------------

GSM_REFS = {"q2": "1000", "q1": "72", "q3": "5"}


def _gsm_results() -> GradeResults:
    return grade_completions(
        "gsm8k",
        completions={
            "rocm": {"q1": "#### 72", "q2": "The answer is 999.", "q3": "#### 4"},
            "cuda": {"q1": "#### 72.0", "q2": "The answer is 1,000.", "q3": "#### 6"},
        },
        references=GSM_REFS,
    )


class TestGradeCompletions:
    def test_rows_sorted_and_complete(self):
        res = _gsm_results()
        assert [(r.prompt_id, r.device) for r in res.rows] == [
            ("q1", "cuda"),
            ("q1", "rocm"),
            ("q2", "cuda"),
            ("q2", "rocm"),
            ("q3", "cuda"),
            ("q3", "rocm"),
        ]
        assert all(
            r.task == "gsm8k" and r.grader_version == GRADER_VERSION for r in res.rows
        )
        assert res.devices == ("cuda", "rocm")

    def test_outcome_for_is_paired_by_prompt_id(self):
        res = _gsm_results()
        assert res.prompt_ids() == ["q1", "q2", "q3"]
        assert res.outcome_for("cuda") == [True, True, False]
        assert res.outcome_for("rocm") == [True, False, False]

    def test_agreement_both_wrong_differently(self):
        ag = _gsm_results().agreement("cuda", "rocm")
        assert (ag.n, ag.n_answer_agree, ag.n_outcome_agree) == (3, 1, 2)
        # q3: both wrong (6 vs 4) -> outcome agrees but the answers do not.
        assert ag.disagree_ids == ("q2", "q3")
        assert ag.answer_agreement == pytest.approx(1 / 3)

    def test_identical_records_full_agreement(self):
        comps = {"q1": "#### 72", "q2": "no answer", "q3": "#### 5"}
        res = grade_completions("gsm8k", {"a": comps, "b": dict(comps)}, GSM_REFS)
        assert res.outcome_for("a") == res.outcome_for("b")
        ag = res.agreement("a", "b")
        assert (ag.n_answer_agree, ag.n_outcome_agree, ag.disagree_ids) == (3, 3, ())
        assert ag.answer_agreement == 1.0

    def test_byte_identical_when_graded_twice(self):
        assert _gsm_results().to_jsonl() == _gsm_results().to_jsonl()

    def test_jsonl_round_trip(self, tmp_path):
        res = _gsm_results()
        path = tmp_path / "rows.jsonl"
        res.write_jsonl(path)
        assert path.read_text(encoding="utf-8") == res.to_jsonl()
        rows = rows_from_jsonl(path.read_text(encoding="utf-8").splitlines())
        assert tuple(rows) == res.rows

    def test_row_json_canonical(self):
        row = GradeRow("gsm8k", "q1", "cuda", True, "72", "ok")
        assert row.to_json() == canonical_json(
            {
                "detail": "ok",
                "device": "cuda",
                "extracted": "72",
                "grader_version": GRADER_VERSION,
                "outcome": True,
                "prompt_id": "q1",
                "task": "gsm8k",
            }
        )

    def test_mismatched_prompt_ids_raise(self):
        with pytest.raises(ValueError, match="missing \\['q3'\\]"):
            grade_completions("gsm8k", {"a": {"q1": "", "q2": ""}}, GSM_REFS)

    def test_unknown_task(self):
        with pytest.raises(ValueError, match="unknown task"):
            grade_completions("mmlu", {}, {})

    def test_unknown_device(self):
        with pytest.raises(KeyError):
            _gsm_results().outcome_for("tpu")

    def test_function_call_task(self):
        ref = {"name": "search", "arguments": {"q": "Paris"}}
        res = grade_completions(
            "function_call",
            {
                "cuda": {"p": '{"name": "search", "arguments": {"q": "Paris"}}'},
                "rocm": {"p": '{"name": "search", "arguments": {"q": "paris"}}'},
            },
            {"p": ref},
        )
        assert res.outcome_for("cuda") == [True]
        assert res.outcome_for("rocm") == [False]
        assert res.agreement("cuda", "rocm").disagree_ids == ("p",)

    def test_json_task_with_and_without_schema(self):
        res = grade_completions(
            "json",
            {"d": {"a": '{"x": 1}', "b": '{"x": "1"}'}},
            {
                "a": None,
                "b": {"type": "object", "properties": {"x": {"type": "integer"}}},
            },
        )
        assert res.outcome_for("d") == [True, False]

    def test_humaneval_task_needs_flag_and_runs_with_it(self):
        refs = {"h": ADD_TASK}
        comps = {"cpu": {"h": "    return a + b\n"}}
        with pytest.raises(CodeExecutionNotAllowed):
            grade_completions("humaneval", comps, refs)
        res = grade_completions("humaneval", comps, refs, allow_code_execution=True)
        assert res.outcome_for("cpu") == [True]

    def test_humaneval_reference_type_checked(self):
        with pytest.raises(TypeError):
            grade("humaneval", "x", "not a task", allow_code_execution=True)


def test_python_executable_available():
    # The code grader re-launches the current interpreter.
    assert sys.executable
