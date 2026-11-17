"""A breakpoint() in a launched kernel. A device breakpoint stops only under cuda-gdb, so a launch with no cuda-gdb
attached is refused before it is enqueued, naming each breakpoint. A trap a launch reaches anyway maps to
BreakpointFault."""

import os
from pathlib import Path

from .._internals.driver import CUDAError
from ..errors import Span, TargetError

TRAP_STATUSES = frozenset({715, 719})  # ILLEGAL_INSTRUCTION and LAUNCH_FAILED: a breakpoint with no debugger
PROC = Path("/proc")  # the process table the tracer is read from; a test points it at a fake one
DEBUGGER = "cuda-gdb"  # a prefix: the wrapper execs cuda-gdb-python3.N-tui, and comm keeps 15 characters of its name


class BreakpointFault(CUDAError):
    """A device fault that a breakpoint() with no debugger attached caused, named with the breakpoints' lines."""


def tracer_command(proc: Path) -> str | None:
    """The command name of the process that traces this one, or None when none does or there is no /proc (macOS)."""
    try:
        status = (proc / "self" / "status").read_text()
        pid = next(int(line.split()[1]) for line in status.splitlines() if line.startswith("TracerPid:"))
        return (proc / str(pid) / "comm").read_text().strip() if pid else None
    except FileNotFoundError:
        return None


def refuse_without_debugger(sites: tuple[Span, ...], arch: str) -> None:
    """Refuse a launch of a kernel with breakpoints unless cuda-gdb traces this process, naming each breakpoint."""
    if not sites:  # a kernel with no breakpoint needs no tracer, so a launch reads no /proc entry for it
        return
    tracer = tracer_command(PROC) or ""
    if tracer.startswith(DEBUGGER):
        return
    where = ", ".join(f"{site.file}:{site.line}" for site in sites)
    raise TargetError(
        "breakpoint() with no debugger",
        arch,
        f"a device breakpoint at {where} stops only under cuda-gdb, and this process has no debugger attached, "
        "so the launch would fault",
        f"run the program under cuda-gdb, or attach with `cuda-gdb -p {os.getpid()}` to the running process",
    )


def breakpoint_fault(fault: CUDAError, sites: tuple[Span, ...]) -> BreakpointFault | None:
    """The explained fault for a launch whose kernel has breakpoints, or None when the fault has another cause."""
    if not sites or fault.status not in TRAP_STATUSES:
        return None
    where = ", ".join(f"{site.file}:{site.line}" for site in sites)
    return BreakpointFault(
        f"a debugger was expected at breakpoint() on {where}: a device breakpoint stops only under a debugger, so with "
        f"none attached the device trapped and the launch faulted with status {fault.status}. Run the program under "
        f"cuda-gdb, attach with `cuda-gdb -p {os.getpid()}`, or remove the breakpoint()",
        status=fault.status,
        call=fault.call,
        log=fault.log,
    )
