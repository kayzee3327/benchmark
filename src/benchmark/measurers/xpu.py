from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Callable

import torch

from benchmark.measurement import Measurer


class XpuEventMeasurer(Measurer):
    """Device-event timing for native XPU and Kunlunxin's CUDA-compatible API.

    P800/torch_xmlir exposes events through ``torch.cuda``; native PyTorch XPU
    exposes them through ``torch.xpu``. Only work ordered on the current stream
    is timed. Operators using other streams must join them before returning.
    """

    def __init__(self, backend: str = "auto", device: int | None = None):
        if backend not in ("auto", "cuda", "xpu"):
            raise ValueError("backend must be auto, cuda, or xpu")
        if backend == "auto":
            native = getattr(torch, "xpu", None)
            backend = "xpu" if native is not None and native.is_available() else "cuda"
        self.backend = backend
        self.api = getattr(torch, backend, None)
        if self.api is None or not self.api.is_available():
            raise RuntimeError(f"torch.{backend} is unavailable")
        self.device = device

    def _device_guard(self):
        return (
            self.api.device(self.device) if self.device is not None else nullcontext()
        )

    def measure_one(self, fn: Callable[[], Any], batch_size: int) -> float:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        with self._device_guard():
            self.api.synchronize()
            start = self.api.Event(enable_timing=True)
            end = self.api.Event(enable_timing=True)
            start.record()
            for _ in range(batch_size):
                fn()
            end.record()
            self.api.synchronize()
            return start.elapsed_time(end) / batch_size

    def warmup(self, fn: Callable[[], Any], count: int) -> None:
        with self._device_guard():
            for _ in range(count):
                fn()
            self.api.synchronize()
