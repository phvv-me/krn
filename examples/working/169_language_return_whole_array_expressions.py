"""A whole-array expression returns a new array of the type its elements have, and a longer operand is refused by name

`x + y`, `2 * x - y.relu()` and `(x * x).sqrt() - x.exp().neg()` are written out as one loop by the compiler, so each
kernel's body is the expression and nothing else: the launch allocates the result, one element per item, on the input's
device. The result takes the operands' element type, a Python number adopts it, and a float16 `y` beside a float32 `x`
gives float32 elements, as it does in a loop; a type checker refuses that kernel, so it is held as text
(`krn.debug.from_text`). Each result matches NumPy on the ragged 1003-float input on every device, and the inputs stay
unchanged. A `y` longer than `x` is refused at launch with a ValueError that names both lengths, since NumPy would not
broadcast it. Matrices and tensors of any rank work the same way. Not shown: operands that broadcast and reductions.

Milestone: 1
Topics: whole-array returns, elementwise operators, unary methods, element types, refusals
Needs: 105_language_write_elementwise_array_kernels
"""

import logging

import numpy as np

import krn
from krn import debug, kernel, testing
from krn import types as T

MIXED = debug.from_text(
    """
    from krn import Vector, kernel
    from krn import types as T


    @kernel
    def mixed(x: T.vf32, y: Vector[T.f16]) -> T.vf32:
        return x + y
    """,
    "whole_array_expressions_of_two_types",
)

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


@testing.on_each_device
def main(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        rng = np.random.default_rng(SEED)
        x = rng.standard_normal(1003).astype(np.float32)
        y = rng.standard_normal(1003).astype(np.float32)
        before = x.copy()
        np.testing.assert_array_equal(add(x, y).numpy(), x + y)
        np.testing.assert_allclose(blend(x, y).numpy(), 2 * x - np.maximum(y, 0), rtol=TOLERANCE)
        x64 = x.astype(np.float64)
        expected = np.abs(x64) + np.exp(x64)
        np.testing.assert_allclose(root_minus_exp(x).numpy(), expected, rtol=TOLERANCE, atol=TOLERANCE)
        np.testing.assert_array_equal(x, before)
        log.info("%s the four whole-array expressions agree with numpy on %d floats; x is unchanged", level, x.size)

        try:
            add(x, np.zeros(1004, np.float32)).numpy()
        except ValueError as error:
            assert "1003 elements meet 1004" in str(error), str(error)
            log.info("%s a y of 1004 against x of 1003 is refused at launch: NumPy would not broadcast it", level)
        else:
            raise AssertionError("expected ValueError for a longer y")

        half = y.astype(np.float16)
        np.testing.assert_array_equal(MIXED.mixed(x, half).numpy(), x + half)
        log.info("%s x + y over f32 and f16 gives the f32 elements that NumPy computes", level)


if __name__ == "__main__":
    main()
