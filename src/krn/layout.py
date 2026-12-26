import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from ._internals.dataclass import value
from .constants import SPECIALIZATIONS
from .frontend.memory import Tensor
from .runtime.permission import check_write

ALIGNMENT = 16
NARROW_ELEMENTS = 2**31


@value
class Layout:
    """The class of one array's storage, keyed into the specialization of every launch that takes the array.

    order: the axes that carry addresses, the largest stride first.
    unit_axis: the axis whose neighbors are neighbors in memory, if one is.
    contiguous: whether the elements fill their bytes with no gap.
    broadcast: the axes longer than one with stride zero.
    narrow: whether a 32-bit offset reaches every element."""

    order: tuple[int, ...]
    unit_axis: int | None
    contiguous: bool
    broadcast: tuple[int, ...]
    narrow: bool

    @property
    def specialization(self) -> tuple[tuple[int, ...], int | None, bool, tuple[int, ...], bool]:
        """The layout's part of the specialization key."""
        return self.order, self.unit_axis, self.contiguous, self.broadcast, self.narrow

    @property
    def row_major(self) -> bool:
        """The axes that carry addresses run in index order, and the innermost axis longer than one is the unit
        stride."""
        spanning = sorted((*self.order, *self.broadcast))
        return self.order == tuple(sorted(self.order)) and (not spanning or self.unit_axis == spanning[-1])


@lru_cache(maxsize=SPECIALIZATIONS)
def _classify(shape: tuple[int, ...], byte_strides: tuple[int, ...], itemsize: int, byte_offset: int) -> Layout:
    """The layout of storage holding `shape`, whose elements of `itemsize` bytes lie `byte_strides` apart from the
    first, `byte_offset` bytes past its base. Memoized on these values, which every call of a loop repeats."""
    spanning = [axis for axis, extent in enumerate(shape) if extent > 1]
    broadcast = tuple(axis for axis in spanning if byte_strides[axis] == 0)
    addressed = [axis for axis in spanning if byte_strides[axis] != 0]
    order = tuple(sorted(addressed, key=lambda axis: (-byte_strides[axis], axis)))
    return Layout(
        order=order,
        unit_axis=order[-1] if order and byte_strides[order[-1]] == itemsize else None,
        contiguous=not broadcast and _is_contiguous(order, shape, byte_strides, itemsize),
        broadcast=broadcast,
        narrow=_is_narrow(shape, byte_strides, itemsize, byte_offset),
    )


def _is_contiguous(order: Sequence[int], shape: Sequence[int], byte_strides: Sequence[int], itemsize: int) -> bool:
    """Whether the axes of `order` step over one element each, innermost first, so every element fills its own bytes."""
    expected = itemsize
    for axis in reversed(order):
        if byte_strides[axis] != expected:
            return False
        expected *= shape[axis]
    return True


def _is_narrow(shape: Sequence[int], byte_strides: Sequence[int], itemsize: int, byte_offset: int) -> bool:
    """Whether every element lies fewer than 2**31 elements past the pointer a launch passes, which may move down by up
    to `ALIGNMENT` bytes, so a 32-bit element offset reaches each one, and there are fewer than that many of them.
    torch.compile keys the same bound."""
    reach = byte_offset + ALIGNMENT + sum(max(n - 1, 0) * abs(s) for n, s in zip(shape, byte_strides, strict=True))
    return max(reach // itemsize, math.prod(max(n, 1) for n in shape)) < NARROW_ELEMENTS


def layout_of(argument: np.ndarray | Tensor) -> Layout:
    """The layout of an array of any dtype and shape: a host array's, or a device tensor's, read from its view."""
    if isinstance(argument, np.ndarray):
        return _classify(argument.shape, argument.strides, argument.itemsize, 0)
    view = argument.view
    return _classify(view.shape, view.byte_strides, view.itemsize, view.byte_offset)


def product_shape(left: Tensor, right: Tensor, out: Tensor | None = None) -> tuple[int, ...]:
    """The product shape, checking any supplied destination before a library can write to it."""
    a, b = left.shape, right.shape
    if min(len(a), len(b)) < 2 or a[:-2] != b[:-2] or a[-1] != b[-2]:
        raise ValueError(f"matmul needs the same leading axes and matching inner extents, got {a} and {b}")
    shape = (*a[:-1], b[-1])
    if out is not None:
        if out.shape != shape:
            raise ValueError(f"matmul requires an output of shape {shape}, got {out.shape}")
        check_write("out", out.permission, out.device.target.arch)
    return shape
