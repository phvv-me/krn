"""Host CPU allocation and memory available to a benchmark process."""

import os
import resource
import sys
from functools import cache
from pathlib import Path

from ._values import value


@value
class CPUAllocation:
    """Logical CPUs the process may use, its cgroup quota in cores and the resulting usable count."""

    usable_cpus: float
    affinity: tuple[int, ...] | None
    quota: float | None


def bound_host_memory() -> None:
    """Have Linux refuse this process's memory past the host budget, so an outgrown cell ends by name.

    Linux grants an array of any size and kills the process once its touched pages pass the job's limit: board 16's
    part 97n died in flash_prefill's 100,000 query cell on Grace, and the part's later folders had no rows. Past the
    bound an allocation raises MemoryError, which the plugin records as the cell's capacity row. The bound is
    `RLIMIT_DATA`, which counts private writable memory alone, so the address space a device reserves stays out of it,
    and a child process inherits it for itself.
    """
    if sys.platform != "linux":
        return
    _, hard = resource.getrlimit(resource.RLIMIT_DATA)
    budget = host_memory_budget()
    resource.setrlimit(resource.RLIMIT_DATA, (budget if hard == resource.RLIM_INFINITY else min(budget, hard), hard))


def host_memory_budget(total: int | None = None) -> int:
    """Limit host memory to the job's request, its control group and the physical capacity."""
    if total is None:
        physical = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        total = min(physical, _group_limit() or physical)
    requested = os.environ.get("MB_JOB_MEMORY_BYTES")
    if requested is None:
        return total
    budget = int(requested)
    if budget <= 0:
        raise ValueError("MB_JOB_MEMORY_BYTES must be positive")
    return min(total, budget)


def host_memory_room() -> int:
    """Return the host budget capped at the memory free now.

    A cell is sized by the memory free when it starts. Linux reports the memory it can give without swapping as
    `MemAvailable`; elsewhere the budget stands alone. Thor shares its 122 GB between the harness and its GPU, and a
    session sized by the total alone was killed by the kernel in a convolution cell while other work held memory
    (2026-12-21).
    """
    budget = host_memory_budget()
    try:
        text = Path("/proc/meminfo").read_text()
    except OSError:
        return budget
    kib = next((int(line.split()[1]) for line in text.splitlines() if line.startswith("MemAvailable:")), None)
    return budget if kib is None else min(budget, kib * 1024)


def shared_memory_budget(total: int | None = None) -> int:
    """Return half the host budget, the bytes a version's arrays may take on a device with no memory of its own.

    A CPU or an Apple GPU shares the host's memory with the harness, which keeps the inputs, their encoded forms and the
    reference there. Board 10's L1_094 at 100,000 by 32,768 in mxfp8 on Grace held 59 GB of harness arrays when krn's
    decoded operands took the 100 GB job to its limit and the session died (2026-12-07).
    """
    return host_memory_budget(total) // 2


@cache
def _group_limit() -> int | None:
    """The memory limit of this process's control group, of either version, None where it has none.

    A job that runs inside a kept allocation (a held line) is bound by the allocation's group, which the scheduler
    request of the job itself does not name.
    """
    files = [
        Path("/sys/fs/cgroup", "memory" if controllers else "", path.lstrip("/"), name)
        for _, controllers, path in (line.split(":", 2) for line in _text(Path("/proc/self/cgroup")).splitlines())
        if not controllers or "memory" in controllers.split(",")
        for name in ("memory.limit_in_bytes", "memory.max")
    ]
    return min((int(text) for file in files if (text := _text(file)).isdigit()), default=None)


def _text(file: Path) -> str:
    """A file's text, empty when it cannot be read."""
    try:
        return file.read_text().strip()
    except OSError:
        return ""
