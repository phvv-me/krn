"""The warp-sum kernels and helpers that the warp test files share, in one module.

Each kernel and helper is defined once here. The test files import them by this module's path, so a kernel's
operation is registered once: a test module imported by another test module would load a second copy of its kernels,
and the second registration fails with "was edited after it was registered" under --import-mode=importlib.
"""

import re

import numpy as np
import pytest

from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.frontend.kernel import Kernel
from krn.runtime.api import Device

FULL = 64  # whole warps on every target: two simdgroups of 32 on Apple, sixty-four one-lane warps on the CPU


@kernel
def sum_i8(x: Vector[T.i8], out: Vector[T.i8]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def sum_u8(x: Vector[T.u8], out: Vector[T.u8]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def sum_i16(x: Vector[T.i16], out: Vector[T.i16]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def sum_u16(x: Vector[T.u16], out: Vector[T.u16]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def sum_i32(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def sum_u32(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def sum_under_warp_branch(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if warp.index() == 0:
        out[i] = warp.sum(x[i])


CASES = (
    (sum_i8, np.int8),
    (sum_u8, np.uint8),
    (sum_i16, np.int16),
    (sum_u16, np.uint16),
    (sum_i32, np.int32),
    (sum_u32, np.uint32),
)


def _warp_totals(values: np.ndarray, dtype: type[np.generic], width: int) -> np.ndarray:
    """The total of each warp of `width` lanes, wrapped at `dtype`, in every lane of that warp."""
    totals = np.zeros(values.size, dtype)
    for start in range(0, values.size, width):
        totals[start : start + width] = values[start : start + width].sum(dtype=dtype)
    return totals


def shuffles(device: Device) -> bool:
    """Whether the device has the warp shuffle that a reduction reads. A device without it refuses the collective."""
    return device.target.has(Feature.WARP_SHUFFLE)


def refused_by_name(device: Device, name: str, fn: Kernel, *arguments: np.ndarray, launch: Blocks) -> None:
    """Asserts that launching `fn` on `device` is refused before any launch, by a refusal that names the collective,
    the target, the missing WARP_SHUFFLE and a way out. It is the expectation on a device without warp shuffles, never
    a skip."""
    with pytest.raises(TargetError) as caught:
        fn[device](*arguments, launch=launch)
    message = str(caught.value)
    assert name in message and device.target.arch in message and "WARP_SHUFFLE" in message, (device, message)
    assert caught.value.instead, (device, message)


def refused_on_one_lane(device: Device, name: str, fn: Kernel, *arguments: np.ndarray, launch: Blocks) -> None:
    """A warp collective on a device whose warp has one lane is refused by name before launch: the refusal names the
    collective and the target, and gives a way out. The CPU runs the same kernels over its own value, so it refuses
    them."""
    with pytest.raises(TargetError, match=re.escape(name)) as caught:
        fn[device](*arguments, launch=launch)
    assert device.target.arch in str(caught.value) and caught.value.instead, str(caught.value)
