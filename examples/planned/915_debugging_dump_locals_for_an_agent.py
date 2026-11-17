"""Breakpoints an agent can use: a hook that writes the locals to a file and carries on

`pdb` waits for a person, and a breakpoint that waits is a hang for an agent running a command. Python lets the hook
behind `breakpoint()` be replaced with `PYTHONBREAKPOINT`. `krn.debug.record` was such a hook: it wrote the file, the
line, the function and the repr of every local of the calling frame to `breakpoint-N.json` in `KRN_DEBUG_DUMP_DIR`,
then returned, and it went with the emulator's debugger. The kernel runs to the end and the agent reads the files; the
locals are the thread's. `PYTHONBREAKPOINT=0` makes every `breakpoint()` do nothing, which a test run wants.

It is planned and waits on the agentic stop records of #debug-gdb (roadmap/05-profiling/debugging.md): a
`breakpoint()` in a device kernel stops only under cuda-gdb, and no Python hook runs at that stop, so nothing writes
`breakpoint-N.json` for an agent to read. The emulator and `krn.debug.record` were removed, so `krn.emulate` no longer
exists. Until then this runs `clip` on the device with `PYTHONBREAKPOINT=0`, which drops the breakpoint at capture, and
checks the result against NumPy; it runs on the Mac, but it does not write the dump the title promises.

Milestone: 5
Topics: breakpoints, agents, PYTHONBREAKPOINT, recorded locals
Needs: 905_debugging_read_line_info_and_saved_artifacts
Planned: waits on the agentic stop records of #debug-gdb (roadmap/05-profiling/debugging.md)
"""

import logging
import os
from unittest.mock import patch

import numpy as np

import krn
from krn import Items, T, Vector, grid, kernel

log = logging.getLogger("record")
LIMIT = 2.5
VALUES = [0.5, 3.0, 1.0, 9.0, 2.0, 7.5]


@kernel
def clip(limit: T.f32, x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        value = x[i]
        if value > limit:
            breakpoint()
            value = limit
        y[i] = value


def clip_values(values: list[float], hook: str) -> np.ndarray:
    """Run `clip` over `values` on the device, with `breakpoint()` handled by the hook named `hook`."""
    with patch.dict(os.environ, {"PYTHONBREAKPOINT": hook}):
        x, y = np.array(values, np.float32), np.zeros(len(values), np.float32)
        clip[krn.device()](T.f32(LIMIT), x, y, launch=Items(len(values)))
    return y


# Cases
# C1 Input: x = [0.5, 3.0, 1.0, 9.0, 2.0, 7.5] and limit 2.5, run with PYTHONBREAKPOINT=0.
# C2 Types and levels: f32 values; level device.
# C3 Oracle: np.minimum(x, 2.5), computed in float32 and exact.
# C4 Metric: == on the clipped values.
# C5 Conditioning: none, every value is exact in binary.
# C6 Boundary: PYTHONBREAKPOINT=0 drops every breakpoint(), so the kernel runs to the end and writes its values.
def main() -> None:
    x = np.array(VALUES, np.float32)
    y = clip_values(VALUES, "0")
    assert np.array_equal(y, np.minimum(x, np.float32(LIMIT))), y
    log.info("[device] with PYTHONBREAKPOINT=0 the kernel carried on: y = %s", y.tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
