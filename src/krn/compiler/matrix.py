import math

from .dtypes import fp
from .layout import Shape, SharedLayout

FP8 = (fp(4, 3), fp(5, 2))


def plane(shape: tuple[int, ...], elem_bytes: int) -> tuple[SharedLayout, int]:
    """The shared layout of a tile's plane, whose last axis is the columns and whose other axes flatten into rows, and
    the bytes that plane takes."""
    rows, cols = math.prod(shape[:-1]), shape[-1]
    layout = SharedLayout.infer(Shape(rows=rows, cols=cols, elem_bytes=elem_bytes), ())
    return layout, rows * layout.swizzle.row_stride
