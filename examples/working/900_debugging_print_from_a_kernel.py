"""Print and assert inside a kernel: Python's own statements keep their meaning on the device

`print(...)` writes a line from every thread that reaches it. The lines reach the terminal at the next `device.sync()`,
in no fixed order across threads. `assert condition, "text"` fails the lane that reaches it: the other lanes finish, and
the host raises an error that names the line. A real kernel holds the `print` itself. Here it is text, which
`krn.debug.from_text` imports as a module, since krn's own files are linted against `print`.

Milestone: 4
Topics: print, assert, device errors
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import numpy as np

import krn
from krn import debug
from krn.errors import TargetError

log = logging.getLogger("900_debugging_print_from_a_kernel")
PRINTING = debug.from_text(
    """
    from krn import T, Vector, items, kernel


    @kernel
    def reciprocal(x: Vector[T.f32], out: Vector[T.f32]) -> None:
        for i in items(x):
            assert x[i] != 0.0, "x must not be zero"
            print("thread", i, "reads", x[i])
            out[i] = 1.0 / x[i]
    """,
    "printing",
)


def main() -> None:
    device = krn.device()
    x, out = krn.tensor(np.array([1.0, 2.0, 4.0], np.float32)), krn.zeros(3)
    try:
        PRINTING.reciprocal(x, out)
    except TargetError as refused:
        log.info("[device %s] refuses by name: %s", device.target.arch, refused)
        return
    device.sync()
    np.testing.assert_array_equal(out.numpy(), [1.0, 0.5, 0.25])
    log.info("[device %s] three lanes printed what they read", device.target.arch)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
