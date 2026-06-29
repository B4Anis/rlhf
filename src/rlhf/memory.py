"""VRAM reporting helpers. On 8GB we check headroom after every model load."""
from __future__ import annotations

import torch

_GIB = 1024 ** 3


def _gib(n: int) -> float:
    return n / _GIB


def cuda_available() -> bool:
    return torch.cuda.is_available()


def gpu_mem(tag: str = "") -> None:
    if not cuda_available():
        print(f"[mem] {tag}: CUDA not available")
        return
    alloc = _gib(torch.cuda.memory_allocated())
    reserved = _gib(torch.cuda.memory_reserved())
    total = _gib(torch.cuda.get_device_properties(0).total_memory)
    free = total - reserved
    print(
        f"[mem] {tag:<16} allocated={alloc:5.2f} GiB  "
        f"reserved={reserved:5.2f} GiB  free={free:5.2f}/{total:5.2f} GiB"
    )


def reset_peak() -> None:
    if cuda_available():
        torch.cuda.reset_peak_memory_stats()


def peak_mem(tag: str = "") -> None:
    if cuda_available():
        peak = _gib(torch.cuda.max_memory_allocated())
        print(f"[mem] {tag:<16} peak_allocated={peak:5.2f} GiB")
