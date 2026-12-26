"""Opt-in host timings for a single specialization lookup."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter_ns


@dataclass(frozen=True, slots=True)
class BuildTime:
    """One attempted stage, in execution order."""

    stage: str
    host_ns: int


def measure[R, **P](
    records: list[BuildTime] | None, stage: str, action: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> R:
    """Time the action alone, including a pass that refuses its input."""
    if records is None:
        return action(*args, **kwargs)
    start = perf_counter_ns()
    try:
        return action(*args, **kwargs)
    finally:
        records.append(BuildTime(stage, perf_counter_ns() - start))
