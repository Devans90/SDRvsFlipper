"""Check that PyTorch can see and use the GPU. Run with `uv run check-gpu`."""

import sys

import torch


def gpu_matmul_ok(size: int = 256) -> bool:
    """Multiply two random matrices on the GPU and compare against the CPU result.

    Detecting the device isn't enough: this proves CUDA kernels actually launch.
    """
    a = torch.randn(size, size)
    b = torch.randn(size, size)
    on_gpu = (a.cuda() @ b.cuda()).cpu()
    return torch.allclose(on_gpu, a @ b, rtol=1e-3, atol=1e-3)


def main() -> None:
    print(f"torch version:   {torch.__version__}")
    print(f"built for CUDA:  {torch.version.cuda}")
    available = torch.cuda.is_available()
    print(f"CUDA available:  {available}")
    if not available:
        sys.exit(1)

    props = torch.cuda.get_device_properties(0)
    print(f"device:          {props.name}")
    print(f"VRAM:            {props.total_memory / 2**30:.1f} GiB")
    print(f"compute cap.:    {props.major}.{props.minor}")
    ok = gpu_matmul_ok()
    print(f"GPU matmul:      {'OK' if ok else 'MISMATCH'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
