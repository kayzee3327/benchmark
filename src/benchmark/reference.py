from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Reference:
    name: str
    fn: Callable[[], Any]
    output_fn: Callable[[], Any] | None = None
    # Tolerances belong to the pair being compared, not to the run: arms that
    # share the target's arithmetic can be held to bit-exactness while a
    # separately written one is held to its dtype's own rounding. Left unset,
    # the reference uses the comparator passed to ``benchmark``.
    comparator: Callable[[Any, Any], None] | None = None
