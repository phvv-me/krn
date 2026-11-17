"""`int()` of a float constant inside an operation body is the integer the constant names, so a comparison against it
equals the literal's comparison on every device `krn.devices()` lists, and equals NumPy."""

import numpy as np

import krn
from tests.kernels import int_conversion as kernels


def test_int_of_a_float_constant_inside_an_operation_equals_the_literal_on_every_device() -> None:
    x = np.array([0, 1, 3221225471, 3221225472, 4294967295], np.uint32)
    want = x < np.uint32(3221225472)
    for device in krn.devices():
        for name, fn in (("0.75 * 2**32", kernels.mask_folded), ("(1 - 0.25) * 2**32", kernels.mask_one_minus)):
            out = np.zeros(x.shape, np.bool_)
            fn[device](x, out)
            np.testing.assert_array_equal(out, want, err_msg=f"int({name}) on {device}")
