"""Read a tensor's layout: `x.layout` names the axis order, contiguity and alignment that a launch keys its
specialization by.

A transposed view has the other axis order, so it is a different layout from its contiguous copy, and `RowMajor` refuses
it by name with the copy that fixes it. `explain` lists each device tensor argument with its layout class.

Milestone: 1
Topics: layout, views, specialization, named refusals, explain
Needs: none
"""

import logging
from typing import Annotated

import numpy as np

import krn
from krn import RowMajor, items, kernel
from krn import types as T
from krn.errors import LayoutError

log = logging.getLogger("152_language_read_a_tensor_layout")


@kernel
def copy_row_major(x: Annotated[T.mf32, RowMajor], out: T.mf32) -> None:
    for i in items(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = x[i, j]


def main() -> None:
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            contiguous = krn.tensor(values)
            out = krn.empty((3, 4), dtype=T.f32)
            copy_row_major(contiguous, out)
            np.testing.assert_array_equal(out.numpy(), values, err_msg=level)
            assert contiguous.layout.row_major and not contiguous.T.layout.row_major, level
            try:
                copy_row_major(contiguous.T, krn.empty((4, 3), dtype=T.f32))
            except LayoutError as error:
                log.info("%s a transposed view is refused by name: %s", level, str(error).split(": ", 1)[-1][:90])
            else:
                raise AssertionError(f"{level} a transposed view was not refused")
            explained = copy_row_major.explain(contiguous, out)
            rows = [detail for kind, detail, _ in explained.decisions if kind == "strides"]
            log.info("%s the row-major copy matches numpy, and explain shows %s", level, rows[0].split(", ", 2)[-1])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
