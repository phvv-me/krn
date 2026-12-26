"""Stop inside a kernel: write `breakpoint()` where you want to look

On NVIDIA a breakpoint is a trap in a full debug build, which stops under `cuda-gdb` with the kernel's own locals. A
launch that no debugger watches is refused by name before it starts, and so is one on a device without a debugger.
`PYTHONBREAKPOINT=0` drops every breakpoint, as in Python, so the same kernel then just runs.

Milestone: 5
Topics: breakpoints, pdb
Needs: 900_debugging_print_from_a_kernel
"""

import logging
import os

import numpy as np

import krn
from krn import T, Vector, items, kernel
from krn.errors import TargetError

log = logging.getLogger("910_debugging_stop_at_a_breakpoint")


@kernel
def clip(x: Vector[T.f32], y: Vector[T.f32], limit: T.f32) -> None:
    for i in items(x):
        if x[i] > limit:
            breakpoint()
        y[i] = min(x[i], limit)


def main() -> None:
    arch = krn.device().target.arch
    x, y = np.array([0.5, 3.0, 2.5], np.float32), np.zeros(3, np.float32)
    os.environ.pop("PYTHONBREAKPOINT", None)
    try:
        clip(x, y, 2.5)
    except (TargetError, RuntimeError) as refused:
        log.info("[device %s] no debugger is attached: %s", arch, str(refused).partition("\n")[0])
    os.environ["PYTHONBREAKPOINT"] = "0"
    clip(x, y, 2.5)
    np.testing.assert_array_equal(y, [0.5, 2.5, 2.5])
    log.info("[device %s] with PYTHONBREAKPOINT=0 the kernel runs through", arch)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
