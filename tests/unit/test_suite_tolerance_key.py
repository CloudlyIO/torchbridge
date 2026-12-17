"""
CrossBackendTestSuite must look tolerances up under ToleranceDB's keys.

``run()`` passes ``BackendType.value`` to ``BackendTolerance.for_backend``.
``nvidia``, ``amd`` and ``tpu`` have no row in the table, so every GPU and TPU
run was judged at the 1.0e-3 safe default instead of the row the CLI applies
to the same hardware.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from torchbridge.backends.backend_factory import BackendType
from torchbridge.testing import BackendTolerance, CrossBackendTestSuite
from torchbridge.testing.tolerance_db import ToleranceDB

# BackendType value -> the ToleranceDB row the CLI uses for that hardware.
_EXPECTED_KEY = {
    "nvidia": "cuda",
    "amd": "rocm",
    "tpu": "xla",
    "trainium": "trainium",
    "cpu": "cpu",
}


def test_every_backend_type_is_covered():
    """A new BackendType must be given an expected key here."""
    values = {bt.value for bt in BackendType if bt is not BackendType.AUTO}
    assert values == set(_EXPECTED_KEY)


class TestForBackendUsesTheTableKey:
    @pytest.mark.parametrize("value,key", sorted(_EXPECTED_KEY.items()))
    @pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
    def test_backend_type_value_gets_the_same_row_as_its_key(self, value, key, dtype):
        tol = BackendTolerance.for_backend(value, dtype)
        entry = ToleranceDB().get(key, dtype)
        assert (tol.atol, tol.rtol) == (entry.atol, entry.rtol)

    @pytest.mark.parametrize("value", ["nvidia", "amd"])
    def test_gpu_values_reach_a_measured_row(self, value):
        """Both used to miss the table and return the 1.0e-3 default."""
        key = _EXPECTED_KEY[value]
        entry = ToleranceDB().get(key, "float32")
        assert entry.source == "measured"
        assert BackendTolerance.for_backend(value).atol == entry.atol

    def test_nvidia_float32_is_the_cuda_row_not_the_default(self):
        assert BackendTolerance.for_backend("nvidia").atol == pytest.approx(1e-4)

    def test_tpu_reaches_the_xla_row(self):
        """xla is unverified, but its row (0.5) is not the 1.0e-3 default."""
        assert BackendTolerance.for_backend("tpu").atol == 0.5

    @pytest.mark.parametrize("name", ["cuda", "rocm", "xla", "NVIDIA"])
    def test_table_and_mixed_case_names_still_resolve(self, name):
        tol = BackendTolerance.for_backend(name)
        expected = _EXPECTED_KEY.get(name.lower(), name)
        assert tol.atol == ToleranceDB().get(expected, "float32").atol


class _OffsetLinearSuite(CrossBackendTestSuite):
    """Every model after the CPU reference is shifted by ``offset``."""

    offset = 5e-4

    def __init__(self):
        self._builds = 0

    def build_model(self):
        torch.manual_seed(0)
        model = nn.Linear(8, 4)
        if self._builds:
            with torch.no_grad():
                model.bias.add_(self.offset)
        self._builds += 1
        return model

    def build_inputs(self):
        torch.manual_seed(1)
        return {"x": torch.randn(2, 8)}

    def forward(self, model, inputs, device):
        return model(inputs["x"].to(device))


def test_run_judges_an_nvidia_backend_by_the_cuda_row(monkeypatch):
    """A 5e-4 drift is inside the 1.0e-3 default but outside cuda's 1.0e-4,
    so the old lookup passed a run the CUDA tolerance rejects."""
    from torchbridge.backends import backend_factory

    monkeypatch.setattr(
        backend_factory.BackendFactory,
        "get_available_backends",
        staticmethod(lambda: [BackendType.NVIDIA]),
    )
    monkeypatch.setattr(
        backend_factory.BackendFactory,
        "create",
        staticmethod(lambda bt, **kw: SimpleNamespace(device=torch.device("cpu"))),
    )

    [result] = _OffsetLinearSuite().run()

    assert result.error is None
    assert result.backend_name == "nvidia"
    assert result.max_diff == pytest.approx(5e-4, rel=1e-2)
    assert result.passed is False
