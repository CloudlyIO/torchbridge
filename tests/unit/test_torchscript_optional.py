"""
TorchScript is an optional capability of the installed torch (issue #173).

torch 2.16.0 has no ``torch.jit.trace``/``script``/``load``/``save``; only the
classes such as ``torch.jit.ScriptModule`` remain. These tests remove those
functions with monkeypatch, so the 2.16 path is covered on every torch version.
"""

import pytest
import torch
import torch.nn as nn

from torchbridge.backends.compile_compatibility import torchscript_available

_JIT_FUNCTIONS = ("trace", "script", "load", "save")


@pytest.fixture
def no_torchscript(monkeypatch):
    """Make torch.jit look like torch 2.16.0: functions gone, classes kept."""
    for name in _JIT_FUNCTIONS:
        monkeypatch.delattr(torch.jit, name, raising=False)
    assert hasattr(torch.jit, "ScriptModule")


@pytest.fixture
def plain_model_file(tmp_path):
    """A model saved with torch.save(model, path), not TorchScript."""
    model = nn.Linear(4, 2).eval()
    path = tmp_path / "model.pt"
    torch.save(model, str(path))
    return model, path


class TestTorchscriptAvailable:
    def test_false_without_trace_and_load(self, no_torchscript):
        assert torchscript_available() is False

    def test_false_when_only_load_missing(self, monkeypatch):
        monkeypatch.setattr(torch.jit, "trace", lambda *a, **k: None, raising=False)
        monkeypatch.delattr(torch.jit, "load", raising=False)
        assert torchscript_available() is False

    def test_true_when_trace_and_load_present(self, monkeypatch):
        monkeypatch.setattr(torch.jit, "trace", lambda *a, **k: None, raising=False)
        monkeypatch.setattr(torch.jit, "load", lambda *a, **k: None, raising=False)
        assert torchscript_available() is True

    def test_matches_installed_torch(self):
        expected = hasattr(torch.jit, "trace") and hasattr(torch.jit, "load")
        assert torchscript_available() is expected


class TestBenchmarkWithoutTorchscript:
    def test_jit_level_raises_clear_error(self, no_torchscript):
        from torchbridge.cli.benchmark import BenchmarkCommand

        with pytest.raises(RuntimeError) as exc_info:
            BenchmarkCommand._apply_optimization(
                nn.Linear(10, 1).eval(), "jit", (1, 10), torch.device("cpu")
            )
        message = str(exc_info.value)
        assert "TorchScript" in message
        assert torch.__version__ in message
        assert "compile" in message

    def test_other_levels_unaffected(self, no_torchscript):
        from torchbridge.cli.benchmark import BenchmarkCommand

        model = nn.Linear(10, 1)
        out = BenchmarkCommand._apply_optimization(
            model, "basic", (1, 10), torch.device("cpu")
        )
        assert out is model

    def test_loader_loads_plain_torch_save(self, no_torchscript, plain_model_file):
        from torchbridge.cli.benchmark import BenchmarkCommand

        model, path = plain_model_file
        # The benchmark loader uses weights_only=True, so the class must be allowed.
        with torch.serialization.safe_globals([nn.Linear]):
            loaded = BenchmarkCommand._load_model(str(path), torch.device("cpu"))
        assert isinstance(loaded, nn.Linear)
        torch.testing.assert_close(loaded.weight, model.weight)


class TestDoctorWithoutTorchscript:
    def test_reports_not_available_warning(self, no_torchscript):
        from torchbridge.cli.doctor import DoctorCommand

        results = DoctorCommand._check_optimization_frameworks(verbose=False)
        jit_result = next(r for r in results if r.name == "TorchScript")
        assert jit_result.status == "warning"
        assert "not available" in jit_result.message
        assert torch.__version__ in jit_result.message
        assert "issues detected" not in jit_result.message
        assert "model compatibility" not in (jit_result.recommendation or "")
        assert "torch.compile" in (jit_result.recommendation or "")


class TestValidateWithoutTorchscript:
    def test_loader_loads_plain_torch_save(self, no_torchscript, plain_model_file):
        from torchbridge.cli.validate import _load_model_file

        model, path = plain_model_file
        loaded = _load_model_file(str(path))
        assert isinstance(loaded, nn.Linear)
        torch.testing.assert_close(loaded.weight, model.weight)

    def test_unimportable_class_advice_omits_jit_trace(
        self, no_torchscript, plain_model_file, monkeypatch
    ):
        from torchbridge.cli import validate

        def _raise(*args, **kwargs):
            raise AttributeError("Can't get attribute 'MyModel'")

        monkeypatch.setattr(validate.torch, "load", _raise)
        _, path = plain_model_file
        with pytest.raises(RuntimeError) as exc_info:
            validate._load_model_file(str(path))
        message = str(exc_info.value)
        assert "torch.jit.trace" not in message
        assert "importable" in message

    def test_unimportable_class_advice_keeps_jit_trace_when_available(
        self, plain_model_file, monkeypatch
    ):
        from torchbridge.cli import validate

        def _raise(*args, **kwargs):
            raise AttributeError("Can't get attribute 'MyModel'")

        monkeypatch.setattr(validate, "torchscript_available", lambda: True)
        monkeypatch.setattr(torch.jit, "load", lambda *a, **k: _raise(), raising=False)
        monkeypatch.setattr(validate.torch, "load", _raise)
        _, path = plain_model_file
        with pytest.raises(RuntimeError, match=r"torch\.jit\.trace"):
            validate._load_model_file(str(path))

    def test_unreadable_file_names_torchscript_as_reason(
        self, no_torchscript, tmp_path
    ):
        from torchbridge.cli.validate import _load_model_file

        path = tmp_path / "garbage.pt"
        path.write_bytes(b"not a model")
        with pytest.raises(RuntimeError) as exc_info:
            _load_model_file(str(path))
        message = str(exc_info.value)
        assert "Cannot open model file" in message
        assert "TorchScript is not available" in message


class TestQuantizeWithoutTorchscript:
    def test_loader_loads_plain_torch_save(self, no_torchscript, plain_model_file):
        from torchbridge.cli.quantize import QuantizeCommand

        model, path = plain_model_file
        loaded = QuantizeCommand._load_model(str(path), False, trust_source=True)
        assert isinstance(loaded, nn.Linear)
        torch.testing.assert_close(loaded.weight, model.weight)
