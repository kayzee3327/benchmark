from __future__ import annotations

import traceback
from typing import Any, Callable

from benchmark.result import ValidationResult

Comparator = Callable[[Any, Any], None]

# Below this, a relative error is noise: dividing by a near-zero expected value
# turns a harmless absolute error into a huge ratio. Elements under the floor
# are excluded from the relative stats and counted separately, rather than
# clamped, so the reported figure describes elements it is meaningful for.
_REL_FLOOR = 1e-6


def default_comparator(actual: Any, expected: Any) -> None:
    import torch.testing

    torch.testing.assert_close(actual, expected)


def _dtype_defaults(actual: Any, expected: Any) -> tuple[float, float, bool] | None:
    """``assert_close``'s own defaults for the compared dtype.

    ``default_comparator`` passes no tolerances, so the thresholds it actually
    enforces are torch's per-dtype defaults. Reporting against those keeps the
    default path's mismatch count honest instead of dropping it.
    """
    try:
        import torch
    except ImportError:
        return None
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        return None
    if actual.dtype != expected.dtype:
        return None
    # From torch.testing.assert_close's documented defaults.
    table = {
        torch.float16: (1e-3, 1e-5),
        torch.bfloat16: (1.6e-2, 1e-5),
        torch.float32: (1.3e-6, 1e-5),
        torch.float64: (1e-7, 1e-7),
    }
    pair = table.get(actual.dtype)
    if pair is None:
        return None
    return pair[0], pair[1], False


def make_comparator(
    *,
    rtol: float,
    atol: float,
    equal_nan: bool = False,
) -> Comparator:
    """An ``assert_close`` comparator that carries its own tolerances.

    The tolerances are attached to the returned callable so the failure
    diagnostics can count mismatches against the same thresholds the pass/fail
    decision used. A comparator that does not expose them gets no mismatch
    count, because counting against an arbitrary threshold is what makes the
    diagnostic misleading.
    """
    import torch.testing

    def comparator(actual: Any, expected: Any) -> None:
        torch.testing.assert_close(
            actual, expected, rtol=rtol, atol=atol, equal_nan=equal_nan
        )

    comparator.rtol = rtol
    comparator.atol = atol
    comparator.equal_nan = equal_nan
    return comparator


def _tolerances(comparator: Comparator) -> tuple[float, float, bool] | None:
    """The comparator's declared tolerances, or None if it does not expose any."""
    rtol = getattr(comparator, "rtol", None)
    atol = getattr(comparator, "atol", None)
    if rtol is None or atol is None:
        return None
    return rtol, atol, bool(getattr(comparator, "equal_nan", False))


def _tensor_diff_summary(
    actual: Any,
    expected: Any,
    tol: tuple[float, float, bool] | None = None,
) -> str | None:
    try:
        import torch
    except ImportError:
        return None

    if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
        return _single_tensor_diff(actual, expected, tol)

    if isinstance(actual, (tuple, list)) and isinstance(expected, (tuple, list)):
        if len(actual) != len(expected):
            return f"    length mismatch: {len(actual)} vs {len(expected)}"
        parts = []
        for i, (a, e) in enumerate(zip(actual, expected)):
            s = _tensor_diff_summary(a, e, tol)
            if s is not None:
                parts.append(f"  [{i}]:\n{s}")
        return "\n".join(parts) if parts else None

    if isinstance(actual, dict) and isinstance(expected, dict):
        parts = []
        missing = sorted(set(actual) - set(expected), key=repr)
        if missing:
            parts.append(f"    keys missing from reference: {missing}")
        extra = sorted(set(expected) - set(actual), key=repr)
        if extra:
            parts.append(f"    keys missing from target: {extra}")
        for k in actual:
            if k in expected:
                s = _tensor_diff_summary(actual[k], expected[k], tol)
                if s is not None:
                    parts.append(f"  [{k!r}]:\n{s}")
        return "\n".join(parts) if parts else None

    return None


def _single_tensor_diff(
    actual: Any,
    expected: Any,
    tol: tuple[float, float, bool] | None = None,
) -> str | None:
    import torch

    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        return None

    # Guard before subtracting. Mismatched shapes would either raise from
    # inside the diff — losing the validation result the comparator already
    # produced — or broadcast silently and report a clean diff for tensors that
    # are not comparable at all.
    if actual.shape != expected.shape:
        return (
            f"    shape mismatch: {list(actual.shape)} (target) "
            f"vs {list(expected.shape)} (reference)"
        )

    header = [f"    shape: {list(actual.shape)}  dtype: {actual.dtype}"]
    if actual.dtype != expected.dtype:
        header[0] = (
            f"    shape: {list(actual.shape)}  dtype: {actual.dtype} (target) "
            f"vs {expected.dtype} (reference)"
        )

    numel = actual.numel()
    if numel == 0:
        return "\n".join(header + ["    empty tensor"])

    actual_f = actual.detach().float()
    expected_f = expected.detach().float()

    # Non-finite values poison every reduction, so a single NaN would otherwise
    # make all five statistics read `nan` — including for two identical
    # tensors. Report them as counts and describe the finite part separately.
    finite = torch.isfinite(actual_f) & torch.isfinite(expected_f)
    nonfinite = int((~finite).sum().item())
    lines = list(header)
    if nonfinite:
        a_bad = int((~torch.isfinite(actual_f)).sum().item())
        e_bad = int((~torch.isfinite(expected_f)).sum().item())
        lines.append(
            f"    non-finite   : {nonfinite} / {numel} positions "
            f"({a_bad} in target, {e_bad} in reference)"
        )
    if nonfinite == numel:
        return "\n".join(lines + ["    no finite values to compare"])

    abs_diff = (actual_f - expected_f).abs()[finite]
    expected_abs = expected_f.abs()[finite]

    lines.append(f"    max abs diff : {abs_diff.max().item():.6e}")
    lines.append(f"    mean abs diff: {abs_diff.mean().item():.6e}")

    # Relative error only over elements whose reference value is large enough
    # for the ratio to mean something.
    big = expected_abs >= _REL_FLOOR
    excluded = int((~big).sum().item())
    if bool(big.any()):
        rel_diff = abs_diff[big] / expected_abs[big]
        lines.append(f"    max rel diff : {rel_diff.max().item():.6e}")
        lines.append(f"    mean rel diff: {rel_diff.mean().item():.6e}")
        if excluded:
            lines.append(
                f"    (rel over {int(big.sum().item())} elements with "
                f"|ref| >= {_REL_FLOOR:g}; {excluded} below it excluded)"
            )
    else:
        lines.append(
            f"    max rel diff : n/a (all |ref| < {_REL_FLOOR:g})"
        )

    # Count mismatches against the tolerances the verdict used, or not at all.
    # The previous hardcoded pair was unrelated to the caller's comparator, so
    # a passing run could report most of its elements as mismatched.
    if tol is None:
        lines.append(
            "    mismatched   : n/a (comparator declares no tolerances; "
            "use make_comparator)"
        )
    else:
        rtol, atol, equal_nan = tol
        bad = abs_diff > atol + rtol * expected_abs
        mismatched = int(bad.sum().item())
        if nonfinite and not equal_nan:
            mismatched += nonfinite
        pct = 100.0 * mismatched / numel
        lines.append(
            f"    mismatched   : {mismatched} / {numel} ({pct:.2f}%) "
            f"at rtol={rtol:g} atol={atol:g}"
        )

    return "\n".join(lines)


def validate(
    target_output: Any,
    reference_name: str,
    reference_output: Any,
    comparator: Comparator,
) -> ValidationResult:
    try:
        comparator(target_output, reference_output)
        passed = True
        error = None
    except Exception as e:
        passed = False
        error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"

    # Diagnostics must not be able to mask the verdict: a shape or dtype
    # problem in the outputs is reported as a diff line, and anything
    # unforeseen is swallowed rather than raised over a result we already have.
    tol = _tolerances(comparator)
    if tol is None and comparator is default_comparator:
        tol = _dtype_defaults(target_output, reference_output)
    try:
        diff_summary = _tensor_diff_summary(target_output, reference_output, tol)
    except Exception as e:  # pragma: no cover - diagnostics are best-effort
        diff_summary = f"    diff unavailable: {type(e).__name__}: {e}"

    return ValidationResult(
        reference_name=reference_name,
        passed=passed,
        error=error,
        diff_summary=diff_summary,
    )
