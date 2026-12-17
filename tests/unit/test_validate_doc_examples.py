"""
The ``tb-validate`` examples in the README and the docs must parse.

Each documented command is run through the real argument parsers (both the
standalone ``tb-validate`` entry point and ``torchbridge validate``) with
``ValidateCommand.execute`` stubbed out, so nothing runs past argument
parsing. An example that argparse rejects, such as a bare ``--cert`` followed
by another flag, fails here instead of in a user's terminal (issue #130).
"""

import shlex
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_FILES = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").rglob("*.md"))]


def _fenced_lines(text: str) -> list[str]:
    """Return the lines inside ``` fences, with backslash continuations joined."""
    lines: list[str] = []
    in_fence = False
    pending = ""
    for raw in text.splitlines():
        if raw.lstrip().startswith("```"):
            in_fence = not in_fence
            pending = ""
            continue
        if not in_fence:
            continue
        line = pending + raw.strip()
        if line.endswith("\\"):
            pending = line[:-1] + " "
            continue
        pending = ""
        lines.append(line)
    return lines


def _validate_examples() -> list[tuple[str, list[str]]]:
    """Collect (location, argv-after-the-command) for every documented example."""
    examples = []
    for path in DOC_FILES:
        for line in _fenced_lines(path.read_text(encoding="utf-8")):
            if not line.startswith(("tb-validate", "torchbridge validate")):
                continue
            tokens = shlex.split(line, comments=True)
            if tokens[:1] == ["tb-validate"]:
                argv = tokens[1:]
            elif tokens[:2] == ["torchbridge", "validate"]:
                argv = tokens[2:]
            else:
                continue
            examples.append((f"{path.relative_to(REPO_ROOT)}: {line}", argv))
    return examples


EXAMPLES = _validate_examples()


def test_examples_were_found():
    """Guard against the extractor silently matching nothing."""
    assert any("--cert" in argv for _, argv in EXAMPLES)
    assert len(EXAMPLES) >= 10


@pytest.mark.parametrize(
    ("location", "argv"), EXAMPLES, ids=[loc for loc, _ in EXAMPLES]
)
def test_example_parses_with_tb_validate(location, argv):
    from torchbridge.cli import validate as validate_mod

    with (
        patch.object(sys, "argv", ["tb-validate", *argv]),
        patch.object(
            validate_mod.ValidateCommand, "execute", return_value=0
        ) as execute,
    ):
        try:
            rc = validate_mod.main()
        except SystemExit as exc:
            pytest.fail(f"argparse rejected {location!r} (exit {exc.code})")
    assert rc == 0
    execute.assert_called_once()


@pytest.mark.parametrize(
    ("location", "argv"), EXAMPLES, ids=[loc for loc, _ in EXAMPLES]
)
def test_example_parses_with_torchbridge_validate(location, argv):
    from torchbridge import cli
    from torchbridge.cli.validate import ValidateCommand

    with patch.object(ValidateCommand, "execute", return_value=0) as execute:
        rc = cli.main(["validate", *argv])
    assert rc == 0, f"argparse rejected {location!r}"
    execute.assert_called_once()


def test_cert_example_keeps_otel_as_a_flag():
    """The documented --cert/--otel example sets both, with --cert taking a path."""
    from torchbridge.cli import validate as validate_mod

    cert_examples = [argv for _, argv in EXAMPLES if "--cert" in argv]
    assert cert_examples
    for argv in cert_examples:
        with (
            patch.object(sys, "argv", ["tb-validate", *argv]),
            patch.object(
                validate_mod.ValidateCommand, "execute", return_value=0
            ) as execute,
        ):
            validate_mod.main()
        args = execute.call_args.args[0]
        assert args.cert and not args.cert.startswith("-")
        if "--otel" in argv:
            assert args.otel is True
