"""A launch-planned global allocation, checked on the host before the launch that fills it.

The host allocates a returned array once per launch, so its size is fixed before any kernel runs: non-negative extents,
a concrete byte-addressable element type, bytes that fit the target, and, when the result is returned uninitialized,
a launch whose writes cover each element once.
"""

from functools import cached_property
from math import prod

from krn._internals.dataclass import value

from ..errors import CaptureError
from .dtypes import Dtype


@value
class GlobalAllocation:
    """An array in global memory that the host allocates before the launch.

    shape: the extents, one or more, each a non-negative int.
    dtype: the element type, concrete and byte-addressable; packed, sub-byte and Python number types are refused.
    capacity: the bytes the target can hold, or None when it reports none, which skips the size check.
    target: the device name that the messages name.
    covered: the elements the launch writes once each when the result is returned uninitialized, else None.
    """

    shape: tuple[int, ...]
    dtype: Dtype
    capacity: int | None
    target: str
    covered: int | None = None

    def __post_init__(self) -> None:
        if not self.shape or any(not isinstance(extent, int) or extent < 0 for extent in self.shape):
            raise CaptureError(None, f"a global allocation needs one or more non-negative extents, got {self.shape}")
        if self.dtype.lane is not None or not (self.dtype.standard or self.dtype.one_per_byte) or self.dtype.is_py:
            raise CaptureError(
                None,
                f"a global allocation needs a concrete byte-addressable element type, got {self.dtype}; packed and "
                "sub-byte element types are not admitted until their physical store is",
            )
        if self.capacity is not None and self.nbytes > self.capacity:
            raise CaptureError(
                None,
                f"{self.elements} elements of {self.dtype} need {self.nbytes} bytes, but {self.target} holds "
                f"{self.capacity}; allocate fewer elements or split the work across launches",
            )
        if self.covered is not None and self.covered < self.elements:
            raise CaptureError(
                None,
                f"elements {self.covered} to {self.elements - 1} stay unwritten, so the returned array would hold "
                "undefined values there; write each element in an items(n) loop over the whole extent",
            )
        if self.covered is not None and self.covered > self.elements:
            raise CaptureError(
                None,
                f"the launch writes {self.covered} elements, but the array has {self.elements}: elements "
                f"{self.elements} to {self.covered - 1} do not exist; cover exactly the array's extent",
            )

    @cached_property
    def elements(self) -> int:
        return prod(self.shape)

    @cached_property
    def nbytes(self) -> int:
        return self.elements * self.dtype.storage_bytes


@value
class OutputPlan:
    """The host allocation of one returned array, planned before the launch that fills it.

    name: the kernel's local that the launch returns. allocation: the global array the host allocates once per launch.
    fill: the Python number the host writes into every element before the launch, or None for an uninitialized array.
    Every launch allocates a fresh array that the caller owns, so no result aliases another.
    """

    name: str
    allocation: GlobalAllocation
    fill: bool | int | float | None = None

    @property
    def zero_work(self) -> bool:
        """A zero-element result allocates no bytes and runs no kernel: the caller gets an empty array."""
        return self.allocation.elements == 0
