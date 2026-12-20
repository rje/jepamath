"""Device resolution and accelerator helpers for CUDA, TorchTPU (`tpu`), and CPU."""

from __future__ import annotations

import contextlib

import torch


def _device_type(dev: str | torch.device | None) -> str:
    if dev is None:
        return "cpu"
    return torch.device(dev).type


def resolve_device(spec: str = "auto") -> torch.device:
    """Resolve 'auto' (or empty string) -> cuda -> TorchTPU ('tpu') -> cpu."""
    s = (spec or "auto").strip().lower()
    if s != "auto":
        return torch.device(s)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        acc = torch.accelerator.current_accelerator()
        if acc is not None and acc.type != "cpu":
            return torch.device(acc.type)
    return torch.device("cpu")


def is_cuda(dev: str | torch.device | None) -> bool:
    return _device_type(dev) == "cuda"


def is_tpu(dev: str | torch.device | None) -> bool:
    return _device_type(dev) == "tpu"


def synchronize(dev: str | torch.device | None = None) -> None:
    dt = _device_type(dev)
    if dt == "cuda":
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    elif dt == "tpu":
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            torch.accelerator.synchronize()


def autocast_ctx(
    dev: str | torch.device,
    dtype: torch.dtype | None = torch.bfloat16,
    enabled: bool = True,
):
    if not enabled or dtype is None:
        return contextlib.nullcontext()
    dt = _device_type(dev)
    if dt not in ("cuda", "tpu", "cpu"):
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=dt, dtype=dtype, enabled=True)


def max_memory_gb(dev: str | torch.device) -> float:
    if _device_type(dev) == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 1e9, 1)
    return 0.0
