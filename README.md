# benchmark

A generic Python benchmark framework for operator optimization. Define what to run — the framework validates correctness and measures performance.

## Project structure

```
benchmark/
├── src/
│   └── benchmark/       # package source
│       ├── measurers/   # built-in measurers (cpu, npu)
│       ├── benchmark.py
│       ├── config.py
│       ├── measurement.py
│       ├── reference.py
│       ├── result.py
│       ├── utils.py
│       └── validation.py
├── examples/
├── tests/
└── pyproject.toml
```

## Install

```bash
cd benchmark
pip install -e .
```

After this, `import benchmark` works from anywhere in the virtualenv.

## Quick start

```python
from benchmark import (
    BenchmarkConfig,
    Reference,
    WallClockMeasurer,
    benchmark,
    print_result,
)

target = lambda: sorted(range(1000, 0, -1))

references = [
    Reference("list_range", lambda: list(range(1, 1001))),
]

result = benchmark(
    target=target,
    references=references,
    comparator=lambda actual, expected: (
        None if actual == expected
        else (_ for _ in ()).throw(AssertionError("mismatch"))
    ),
    measurer=WallClockMeasurer(),
    config=BenchmarkConfig(warmup=10, repeat=50),
)

print_result(result)
```

Output:

```
Validation
----------------------------------------
  list_range: PASS

Measurement
----------------------------------------
  Name        Min (ms)  Median (ms)  Mean (ms)
  ----------  --------  -----------  ---------
  target        0.0135       0.0136     0.0137
  list_range    0.0104       0.0104     0.0106

Speedup (target / reference median)
----------------------------------------
  vs list_range: 0.76x
```

## Custom comparator

The default comparator uses `torch.testing.assert_close` with torch's per-dtype
defaults. For custom tolerances on tensor outputs, use `make_comparator`:

```python
from benchmark import make_comparator

result = benchmark(
    target=..., references=...,
    comparator=make_comparator(rtol=2e-2, atol=1e-6),
)
```

Prefer it over writing the `assert_close` call yourself: it attaches the
tolerances to the comparator, which is what lets the failure diagnostics count
mismatches against the same thresholds the pass/fail decision used. A
comparator that does not expose `rtol`/`atol` still works, but its mismatch
count is reported as `n/a` rather than against a guess.

Pick `atol` with the magnitude of your outputs in mind. It is an absolute
floor, so an `atol` at or above typical `|output|` passes everything on its own
and makes `rtol` irrelevant — the comparison then cannot fail no matter how
wrong the target is.

Any callable works, for non-tensor outputs or a different notion of closeness:

```python
def my_comparator(actual, expected):
    if abs(actual - expected) > 1e-3:
        raise AssertionError(f"too far: {actual} vs {expected}")
```

## Failure diagnostics

When validation fails, the framework prints a per-tensor summary: max and mean
absolute difference, max and mean relative difference, non-finite counts, and
the mismatch count against the comparator's tolerances.

Two details worth knowing. Relative error is computed only over elements whose
reference magnitude is at least `1e-6`; smaller ones are excluded and counted,
since dividing by a near-zero reference turns a harmless absolute error into a
huge ratio. And non-finite positions are reported separately rather than being
allowed to propagate `nan` into every other statistic.

Shape, dtype and length mismatches are reported as such instead of being
compared — the diagnostics never raise over a verdict that has already been
decided.

## Custom measurer

`WallClockMeasurer` uses `time.perf_counter` — fine for CPU work, not for async device execution. For CUDA/NPU, subclass `Measurer`:

```python
from benchmark import Measurer, MeasurementResult, BenchmarkConfig
import statistics

class CudaEventMeasurer(Measurer):
    def measure(self, fn, config):
        import torch
        for _ in range(config.warmup):
            fn()
            torch.cuda.synchronize()
        times = []
        for _ in range(config.repeat):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        return MeasurementResult(
            times_ms=times,
            min_ms=min(times),
            median_ms=statistics.median(times),
            mean_ms=statistics.mean(times),
        )
```

## Run tests

```bash
cd /path/to/benchmark
python -m pytest tests/ -v
```

## XPU event timing

`XpuEventMeasurer` supports native `torch.xpu` and the `torch.cuda`-compatible
Kunlunxin runtime. For P800, use `XpuEventMeasurer(backend="cuda")`. It measures
the current-stream event interval in milliseconds per call; host launch gaps
are included. Operators using other streams must join them before returning.
