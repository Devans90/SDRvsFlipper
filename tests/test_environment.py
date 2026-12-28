"""Smoke tests for the Python/PyTorch environment."""

import pytest
import torch

from rf_emitter.check_gpu import gpu_matmul_ok


def test_package_imports() -> None:
    import rf_emitter

    assert rf_emitter.__doc__


def test_torch_is_cuda_build() -> None:
    # Fails if a CPU-only wheel (e.g. from PyPI) replaced the CUDA one.
    assert torch.version.cuda is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_gpu_matmul() -> None:
    assert gpu_matmul_ok()
