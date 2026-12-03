from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from benchmark import XpuEventMeasurer
from benchmark.measurers import xpu


def fake_api(log):
    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            log.append("record")

        def elapsed_time(self, other):
            return 12.0

    return SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: log.append("sync"),
        Event=Event,
        device=lambda device: nullcontext(),
    )


@pytest.mark.parametrize("backend", ["cuda", "xpu"])
def test_event_order_and_per_call_units(monkeypatch, backend):
    log = []
    monkeypatch.setattr(xpu.torch, backend, fake_api(log))
    measurer = XpuEventMeasurer(backend=backend, device=0)
    assert measurer.measure_one(lambda: log.append("run"), 3) == 4.0
    assert log == ["sync", "record", "run", "run", "run", "record", "sync"]
    log.clear()
    measurer.warmup(lambda: log.append("run"), 2)
    assert log == ["run", "run", "sync"]
    with pytest.raises(ValueError):
        measurer.measure_one(lambda: None, 0)


def test_auto_native_xpu_and_unavailable(monkeypatch):
    monkeypatch.setattr(xpu.torch, "xpu", fake_api([]))
    assert XpuEventMeasurer().backend == "xpu"
    monkeypatch.setattr(xpu.torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(xpu.torch, "cuda", fake_api([]))
    assert XpuEventMeasurer().backend == "cuda"
    monkeypatch.setattr(xpu.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        XpuEventMeasurer()
    with pytest.raises(ValueError):
        XpuEventMeasurer("npu")
