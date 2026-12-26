"""
A view krn cannot execute is refused with its strides and the copy that fixes it, and the copy gives the same values

Fortran order, a transpose and a strided slice are views whose memory is not C-contiguous, and krn executes only
C-contiguous memory for now. The gate that refuses such an array names its shape and strides, the reason, and the copy
that makes it contiguous, and the error is a ValueError. An explicit `np.ascontiguousarray` keeps the values and their
logical order, and a tensor built from the copy holds the same numbers as the array on every device. Not shown: the
tensor constructors and `to_device` raising this error on their own. A Fortran-ordered array passed to `krn.tensor` is
copied without a refusal on both devices, and the item expects a refusal; that is recorded as a finding.

Milestone: 2
Topics: unsupported views, C-contiguous memory, strides in messages, explicit copies, layout promise
Needs: 125_language_view_a_transpose_without_copying
"""

import logging

import numpy as np

import krn
from krn.errors import UnsupportedViewError, require_c_contiguous

log = logging.getLogger("287_numerics_layout_refuses_views_with_the_copy_to_make")


def main() -> None:
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    fortran = np.asfortranarray(values)
    try:
        require_c_contiguous(fortran)
    except UnsupportedViewError as error:
        message = str(error)
        assert "strides" in message and "np.ascontiguousarray" in message, message
        assert isinstance(error, ValueError)
        log.info("[inspect] a Fortran-ordered array is refused: %s", message)
    else:
        raise AssertionError("a Fortran-ordered array passed the C-contiguity gate")
    require_c_contiguous(values)

    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        contiguous = np.ascontiguousarray(fortran)
        tensor = krn.tensor(contiguous, device=device)
        np.testing.assert_array_equal(tensor.numpy(), values)
        log.info(
            "%s the explicit contiguous copy holds the values of the view: %s", level, tensor.numpy().ravel().tolist()
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
