"""A whole-array expression returns a new array, and a longer operand or a second element type is refused by name

`x + y`, `2 * x - y.relu()` and `(x * x).sqrt() - x.exp().neg()` are written out as one loop by the compiler, so each
kernel's body is the expression and nothing else: the launch allocates the result, one element per item, on the input's
device. The result takes the operands' element type, and a Python number adopts it. Each result matches NumPy on the
ragged 1003-float input on every device, and the inputs stay unchanged. A `y` longer than `x` is refused at launch with
a ShapeError that names `y`, since NumPy would not broadcast it, and a float16 `y` beside a float32 `x` is refused at
capture, naming both element types and the explicit conversion. Not shown: Matrix outputs, which need block tiles, and
reductions, which keep their own loop.

Milestone: 1
Topics: whole-array returns, elementwise operators, unary methods, element types, refusals
Needs: 105_language_write_elementwise_array_kernels
"""

import logging

import numpy as np

import krn
from krn import Vector, kernel
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError

log = logging.getLogger("169_language_return_whole_array_expressions")
SEED = 0
TOLERANCE = 2**-20


@kernel
def add(x: T.vf32, y: T.vf32) -> T.vf32:
    return x + y


@kernel
def blend(x: T.vf32, y: T.vf32) -> T.vf32:
    return 2 * x - y.relu()


@kernel
def root_minus_exp(x: T.vf32) -> T.vf32:
    return (x * x).sqrt() - x.exp().neg()


@kernel
def mixed(x: T.vf32, y: Vector[T.f16]) -> T.vf32:
    return x + y


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        rng = np.random.default_rng(SEED)
        x = rng.standard_normal(1003).astype(np.float32)
        y = rng.standard_normal(1003).astype(np.float32)
        before = x.copy()
        np.testing.assert_array_equal(add(x, y).numpy(), x + y)
        np.testing.assert_allclose(blend(x, y).numpy(), 2 * x - np.maximum(y, 0), rtol=TOLERANCE)
        x64 = x.astype(np.float64)
        expected = np.abs(x64) + np.exp(x64)  # the second term is minus a negation
        np.testing.assert_allclose(root_minus_exp(x).numpy(), expected, rtol=TOLERANCE, atol=TOLERANCE)
        np.testing.assert_array_equal(x, before)
        log.info("%s the four whole-array expressions agree with numpy on %d floats; x is unchanged", level, x.size)

        try:
            add(x, np.zeros(1004, np.float32)).numpy()
        except ValueError as error:
            assert "y.shape[0] is 1004" in str(error), str(error)
            log.info("%s a y of 1004 against x of 1003 is refused at launch: NumPy would not broadcast it", level)
        else:
            raise AssertionError("expected ShapeError for a longer y")

        try:
            capture(mixed, target=device.target)
        except CaptureError as error:
            message = str(error)
            assert "`x` is f32 and `y` is f16" in message and ".to(T.f32)" in message, message
            log.info("%s x + y over f32 and f16 is refused at capture: one element type, convert the element", level)
        else:
            raise AssertionError("expected CaptureError for mixed element types")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
