"""Feasibility of a compiled schedule: refuse only what a known limit proves illegal, and rank the rest.

`Space.admit` refuses before code generation what the schedule vocabulary already proves. After compilation the
compiler reports the registers and the shared bytes one block uses, and the device's adapter reports the per-block
limits the probe found. A limit the probe did not report proves nothing, so it refuses nothing. `headroom` ranks what
survives and never refuses.
"""

from typing import TYPE_CHECKING

from krn.compiler.schedule import Candidate
from krn.errors import TargetError

if TYPE_CHECKING:
    from krn.runtime.api import Device

INSTEAD = {
    "threads": "use fewer threads per block",
    "registers": "use fewer threads per block or a smaller tile, which needs fewer registers",
    "shared_bytes": "use a smaller tile or fewer stages",
}


def admit(candidate: Candidate, registers: int, shared_bytes: int, device: Device) -> None:
    """Raise the explained `TargetError` for the first known limit one block of the compiled schedule overruns, and
    return when none is overrun. `registers` is per thread, as the compiler reports it; the block demands the threads
    times that, a lower bound of what the allocator takes, so an overrun here is a proof."""
    for name, limit, used in _demands(candidate, registers, shared_bytes, device):
        if used > limit:
            raise TargetError(
                f"{name}={used}",
                device.target.arch,
                f"one block of this schedule needs {used} {name}, and the probe reports {limit} per block",
                INSTEAD[name],
            )


def headroom(candidate: Candidate, registers: int, shared_bytes: int, device: Device) -> float:
    """How far the tightest known limit stays above what one block uses; larger ranks a schedule first. Only a ranking:
    `admit` alone refuses. With no known limit to measure against, the ranking is 0.0, so the schedule ranks last rather
    than first on no evidence."""
    demands = _demands(candidate, registers, shared_bytes, device)
    return min((limit / used for _, limit, used in demands if used), default=0.0)


def _demands(candidate: Candidate, registers: int, shared_bytes: int, device: Device) -> list[tuple[str, int, int]]:
    """The (name, limit, used) of each per-block limit the probe reported, for one block of the compiled schedule."""
    limits = device.adapter.limits
    demands = (
        ("threads", limits.max_threads_per_block, candidate.threads),
        ("registers", limits.registers_per_block, candidate.threads * registers),
        ("shared_bytes", limits.shared_memory_per_block, shared_bytes),
    )
    return [(name, limit, used) for name, limit, used in demands if limit is not None]
