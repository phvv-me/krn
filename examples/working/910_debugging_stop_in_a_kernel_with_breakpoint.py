"""breakpoint() inside a kernel: stop, look at the locals of one thread, step through the kernel's own lines

Write `breakpoint()` where you want to look. On NVIDIA it is a device trap built with full debug information that stops
an attached `cuda-gdb` with the named locals in scope, and a launch with no debugger attached is refused before it is
enqueued, so the stops are for a person: `python -m pdb <this file>` on the card, then `c`, `p i`, `ll`, `n`. Metal has
no device debugger, so on an Apple GPU a launch of a kernel with `breakpoint()` is refused by name at its line, this
file catches that refusal and prints it, and the Xcode GPU debugger is the tool there. The values run here with
`PYTHONBREAKPOINT=0`, which drops the breakpoints at capture, as Python does, and they are checked against NumPy on
every device. The NVIDIA device trap is checked in the device text of its full debug build.

Milestone: 5
Topics: breakpoints, pdb, full debug build
Needs: 905_debugging_read_line_info_and_saved_artifacts
"""

import logging
import os
from unittest.mock import patch

import numpy as np

import krn
from krn import Items, Vector, grid, kernel
from krn import types as T
from krn.debug import Artifact, capture, inspect_kernel
from krn.errors import TargetError

log = logging.getLogger("910_debugging_stop_in_a_kernel_with_breakpoint")


@kernel
def saxpy_with_breakpoint(a: T.f32, x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        if x[i] > 2.0:
            breakpoint()
        y[i] = a * x[i] + y[i]


@kernel
def stop_at_three(x: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i == 3:
        breakpoint()
    x[i] = 1.0


def full_debug_build() -> None:
    """A kernel with breakpoint() is built with full debug information and one trap per breakpoint, on the card."""
    target = krn.device().target
    stop = capture(stop_at_three, target=target)
    debugged = inspect_kernel(stop, target, artifacts=frozenset({Artifact.SOURCE})).source
    assert "emissionKind: FullDebug" in debugged and "call void @llvm.debugtrap()" in debugged
    assert 'DILocalVariable(name: "i",' in debugged
    log.info("[device %s] the kernel with breakpoint() is built with full debug information and one trap", target.arch)


# Cases
# C1 Input: x = [1.0, 2.5, 0.5, 4.0] with a = 2, so the breakpoint is reached by threads 1 and 3; and x = [0.5, 1.0,
#    2.0, 0.25], where no x exceeds 2.0.
# C2 Types and levels: f32 values; level device.
# C3 Oracle: y = np.float32(2) * x + 1 by hand, exact in float32.
# C4 Metric: == on y.
# C5 Conditioning: none, the values are exact in binary.
# C6 Boundary: with no x above 2.0 the breakpoint is never reached and y is still 2 * x + 1.
def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    if device.target.vendor == "apple":
        try:
            saxpy_with_breakpoint[device](T.f32(2.0), np.ones(4, np.float32), np.zeros(4, np.float32), launch=Items(4))
        except TargetError as refusal:
            log.info("%s the breakpoint is refused by name: %s", level, refusal)
        else:
            raise AssertionError("the Apple GPU launched a breakpoint() it cannot stop at")
    elif device.target.vendor == "cpu":
        try:
            full_debug_build()
        except TargetError as refusal:
            assert "the cpu backend has no device debugger" in str(refusal), str(refusal)
            log.info("%s the breakpoint is refused by name: %s", level, refusal.instead)
        else:
            raise AssertionError("the CPU backend built a breakpoint() it cannot stop at")
    else:
        full_debug_build()
    with patch.dict(os.environ, {"PYTHONBREAKPOINT": "0"}):
        for values in ([1.0, 2.5, 0.5, 4.0], [0.5, 1.0, 2.0, 0.25]):
            x, y = np.array(values, np.float32), np.ones(len(values), np.float32)
            saxpy_with_breakpoint[device](T.f32(2.0), x, y, launch=Items(len(values)))
            assert np.array_equal(y, np.float32(2) * x + 1), y
            log.info("%s with PYTHONBREAKPOINT=0 the breakpoints are dropped: y = %s", level, y.tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
