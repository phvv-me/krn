import math
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from ._internals.annotations import annotated, parts, signature
from ._internals.dataclass import Record, value
from .constants import KERNELS, SPECIALIZATIONS
from .errors import LayoutError
from .frontend.memory import Tensor
from .runtime.permission import check_write

if TYPE_CHECKING:
    from .runtime.api import HostArgument

ALIGNMENT = 16
ALIGNMENTS = (1, 2, 4, 8, 16)
DIVISIBILITY = (16, 4)
NARROW_ELEMENTS = 2**31


def _divisibility(count: int) -> int:
    """The class of a count of elements: 16 or 4 when it divides by that, else 1."""
    return next((cls for cls in DIVISIBILITY if count % cls == 0), 1)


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


@value
class Layout:
    """The class of one array's storage, keyed into the specialization of every launch that takes the array. A
    `narrow` array is one every element of which a 32-bit offset reaches."""

    order: tuple[int, ...]
    unit_axis: int | None
    contiguous: bool
    broadcast: tuple[int, ...]
    alignment: int
    extent_divisibility: tuple[int, ...]
    stride_divisibility: tuple[int, ...]
    narrow: bool

    @property
    def specialization(self) -> tuple[tuple[int, ...], int | None, bool, tuple[int, ...], bool]:
        """The layout's part of the specialization key: axis order, unit axis, contiguity, broadcast axes and
        narrowness."""
        return self.order, self.unit_axis, self.contiguous, self.broadcast, self.narrow

    def __post_init__(self) -> None:
        if self.alignment not in ALIGNMENTS:
            raise ValueError(f"alignment {self.alignment} is not a layout class: the classes are {ALIGNMENTS} bytes")
        classes = {1, *DIVISIBILITY}
        found = {*self.extent_divisibility, *self.stride_divisibility}
        if len(self.extent_divisibility) != len(self.stride_divisibility) or not found <= classes:
            raise ValueError(f"divisibility {self.extent_divisibility} and {self.stride_divisibility} are not classes")

    @property
    def col_major(self) -> bool:
        """The axes that carry addresses run against index order, and the outermost axis longer than one is the unit
        stride."""
        spanning = sorted((*self.order, *self.broadcast))
        ordered = self.order == tuple(sorted(self.order, reverse=True))
        return ordered and (not spanning or self.unit_axis == spanning[0])

    def describe(self) -> str:
        """The layout in words, as a refusal names it."""
        words = [f"axis order {self.order}"]
        words.append(f"unit stride on axis {self.unit_axis}" if self.unit_axis is not None else "no unit-stride axis")
        words.append("dense" if self.contiguous else "strided")
        if self.broadcast:
            words.append(f"broadcast axes {self.broadcast}")
        words.append(f"{self.alignment}-byte aligned")
        if not self.narrow:
            words.append(f"reaching past {NARROW_ELEMENTS} elements")
        return ", ".join(words)

    @property
    def row_major(self) -> bool:
        """The axes that carry addresses run in index order, and the innermost axis longer than one is the unit
        stride."""
        spanning = sorted((*self.order, *self.broadcast))
        return self.order == tuple(sorted(self.order)) and (not spanning or self.unit_axis == spanning[-1])

    def __repr__(self) -> str:
        kind = "dense" if self.contiguous else "strided"
        return (
            f"Layout(order={self.order}, unit={self.unit_axis}, {kind}, broadcast={self.broadcast}, "
            f"align={self.alignment}, extents={self.extent_divisibility}, strides={self.stride_divisibility}, "
            f"narrow={self.narrow})"
        )


@lru_cache(maxsize=SPECIALIZATIONS)
def _classify(
    shape: tuple[int, ...], byte_strides: tuple[int, ...], itemsize: int, alignment: int, byte_offset: int
) -> Layout:
    """The layout of storage holding `shape`, whose elements of `itemsize` bytes lie `byte_strides` apart from the
    first, `byte_offset` bytes past a base aligned to `alignment` bytes. Memoized on these values, which every call of
    a loop repeats."""
    spanning = [axis for axis, extent in enumerate(shape) if extent > 1]
    broadcast = tuple(axis for axis in spanning if byte_strides[axis] == 0)
    addressed = [axis for axis in spanning if byte_strides[axis] != 0]
    order = tuple(sorted(addressed, key=lambda axis: (-byte_strides[axis], axis)))
    return Layout(
        order=order,
        unit_axis=order[-1] if order and byte_strides[order[-1]] == itemsize else None,
        contiguous=not broadcast and _is_contiguous(order, shape, byte_strides, itemsize),
        broadcast=broadcast,
        alignment=alignment,
        extent_divisibility=tuple(ALIGNMENT if extent == 1 else _divisibility(extent) for extent in shape),
        stride_divisibility=tuple(
            ALIGNMENT if extent == 1 else _divisibility(stride // itemsize) if stride % itemsize == 0 else 1
            for extent, stride in zip(shape, byte_strides, strict=True)
        ),
        narrow=_is_narrow(shape, byte_strides, itemsize, byte_offset),
    )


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


def layout_of(argument: np.ndarray | Tensor) -> Layout:
    """The layout of an array of any dtype and shape: a host array's, read from its strides and data address, or a
    device tensor's, read from its view."""
    if isinstance(argument, np.ndarray):
        address = argument.ctypes.data
        return _classify(argument.shape, argument.strides, argument.itemsize, math.gcd(address, ALIGNMENT), 0)
    view = argument.view
    return _classify(
        view.shape,
        view.byte_strides,
        view.itemsize,
        math.gcd(view.base_mod_16 + view.byte_offset, ALIGNMENT),
        view.byte_offset,
    )


class Assertion(Record, ABC):
    """A layout a kernel parameter asserts in its `Annotated` metadata. `holds` tests a layout, `spelled` writes the
    marker as an annotation does, and `fix` names the explicit ways out of a violation on the parameter `name`."""

    @abstractmethod
    def fix(self, name: str) -> str:
        """The explicit way out of a violation on the parameter `name`."""

    @abstractmethod
    def holds(self, layout: Layout) -> bool:
        """Whether `layout` meets the assertion."""

    @abstractmethod
    def spelled(self) -> str:
        """The marker as an annotation writes it."""


class RowMajorAssertion(Assertion):
    """`RowMajor`: the axes that carry addresses run in index order, with the unit stride on the innermost one."""

    def fix(self, name: str) -> str:
        return f"pass `{name}.copy()`, or a view of the same values that is row-major"

    def holds(self, layout: Layout) -> bool:
        return layout.row_major

    def spelled(self) -> str:
        return "RowMajor"


class ColMajorAssertion(Assertion):
    """`ColMajor`: the axes that carry addresses run against index order, with the unit stride on the outermost one."""

    def fix(self, name: str) -> str:
        return f"pass `{name}.T.copy().T`, or a view of the same values that is column-major"

    def holds(self, layout: Layout) -> bool:
        return layout.col_major

    def spelled(self) -> str:
        return "ColMajor"


class AlignedAssertion(Assertion):
    """`Aligned[N]`: the base address is a multiple of N bytes, for N a power of two up to 16."""

    alignment: int

    def __post_init__(self) -> None:
        if self.alignment & (self.alignment - 1) or self.alignment < 1:
            raise ValueError(f"Aligned[{self.alignment}]: N is the alignment in bytes, and it must be a power of two")
        if self.alignment not in ALIGNMENTS:
            raise ValueError(
                f"Aligned[{self.alignment}]: layout classes read alignment up to {ALIGNMENT} bytes, so use one of "
                f"{ALIGNMENTS}; a larger alignment needs a class of its own"
            )

    def fix(self, name: str) -> str:
        return f"pass `{name}.copy()`, which allocates its storage aligned for the element type"

    def holds(self, layout: Layout) -> bool:
        return layout.alignment % self.alignment == 0

    def spelled(self) -> str:
        return f"Aligned[{self.alignment}]"


class _Aligned:
    """`Aligned[N]` in an annotation: the base address aligned to N bytes."""

    def __getitem__(self, alignment: int) -> AlignedAssertion:
        return AlignedAssertion(alignment=alignment)


RowMajor = RowMajorAssertion()
ColMajor = ColMajorAssertion()
Aligned = _Aligned()


@lru_cache(maxsize=KERNELS)
def assertions_of[**P, R](function: Callable[P, R]) -> Mapping[str, tuple[Assertion, ...]]:
    """The layout assertions each parameter of `function` declares in its `Annotated` metadata, by name.

    A parameter that declares none is absent."""
    module = sys.modules[function.__module__]
    declared: dict[str, tuple[Assertion, ...]] = {}
    for name, parameter in signature(function).parameters.items():
        _, metadata = parts(annotated(parameter.annotation, module))
        if marks := tuple(mark for mark in metadata if isinstance(mark, Assertion)):
            declared[name] = marks
    return declared


def check_layouts(
    kernel: str, declared: Mapping[str, tuple[Assertion, ...]], arguments: Mapping[str, HostArgument]
) -> None:
    """Refuse the first argument whose layout a declared assertion does not hold, naming the argument, its layout, the
    assertion and the way out. A declaration on a value that is not an array is refused the same way."""
    for name, marks in declared.items():
        argument = arguments.get(name)
        if not isinstance(argument, np.ndarray | Tensor):
            raise TypeError(
                f"{kernel}(): `{name}` is declared {marks[0].spelled()}, which applies to an array, but its argument "
                f"is {type(argument).__name__}"
            )
        layout = layout_of(argument)
        for mark in marks:
            if not mark.holds(layout):
                raise LayoutError(
                    f"{kernel}(): `{name}` is declared {mark.spelled()}, but its layout is {layout.describe()}: "
                    f"{mark.fix(name)}"
                )
