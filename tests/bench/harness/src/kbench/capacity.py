"""Host CPU allocation and memory available to a benchmark process."""

import os

from ._values import value


@value
class CPUAllocation:
    """Logical CPUs the process may use, its cgroup quota in cores and the resulting usable count."""

    usable_cpus: float
    affinity: tuple[int, ...] | None
    quota: float | None


def host_memory_budget(total: int | None = None) -> int:
    """Limit host memory to the scheduler request and the available physical capacity."""
    if total is None:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    requested = os.environ.get("MB_JOB_MEMORY_BYTES")
    if requested is None:
        return total
    budget = int(requested)
    if budget <= 0:
        raise ValueError("MB_JOB_MEMORY_BYTES must be positive")
    return min(total, budget)
