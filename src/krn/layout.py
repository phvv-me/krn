"""The layout of an array argument: the class of its storage that a launch is specialized on, and the assertions a
kernel parameter may declare on it in `Annotated`.

A layout is read from an argument's shape, byte strides and base address. It keeps no extent and no address: the axis
order, the unit-stride axis, contiguity, the broadcast axes, the base alignment up to 16 bytes and the divisibility of
each extent and stride by 16 or 4. The specialization key reads only the first four (`Layout.specialization`), so
arrays of different extents, alignment or divisibility in one class share a compiled kernel, and a new class compiles
once. A declared assertion is checked at each launch, and a violation names the argument, its layout, the assertion and
the explicit way out. Nothing is copied to satisfy an assertion.
"""

import math
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from functools import cache, lru_cache
from typing import TYPE_CHECKING

import numpy as np

from ._internals.annotations import annotated, parts, signature
from ._internals.budget import SPECIALIZATIONS
from ._internals.dataclass import Record, value
from .errors import LayoutError
from .frontend.memory import Tensor

if TYPE_CHECKING:
    from .runtime.api import HostArgument

ALIGNMENT = 16  # bytes: the base alignment a layout class records, the width of one vector load
ALIGNMENTS = (1, 2, 4, 8, 16)
DIVISIBILITY = (16, 4)  # the classes of an extent or an element stride, largest first; any other count is 1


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


@value
class Layout:
    """The class of one array's storage, keyed into the specialization of every launch that takes the array.

    `order` lists the axes that carry addresses, from the largest byte stride to the smallest. `unit_axis` is the
    innermost of them when its stride is one element. `contiguous` says every element fills its own bytes, and
    `broadcast` lists the axes longer than one with a zero stride. `alignment` is the base address's alignment in bytes,
    up to ALIGNMENT. The divisibility fields give each axis's extent and element stride as 16, 4 or 1; an axis of extent
    one is 16, since it constrains no access.
    """

    order: tuple[int, ...]
    unit_axis: int | None
    contiguous: bool
    broadcast: tuple[int, ...]
    alignment: int
    extent_divisibility: tuple[int, ...]
    stride_divisibility: tuple[int, ...]

    @property
    def specialization(self) -> tuple[tuple[int, ...], int | None, bool, tuple[int, ...]]:
        """The layout's part of the specialization key: axis order, unit axis, contiguity and broadcast axes.

        Alignment and divisibility stay out until code generation emits vector loads from them, because a key wider
        than what the compiler reads recompiles a kernel for nothing."""
        return self.order, self.unit_axis, self.contiguous, self.broadcast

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
            f"align={self.alignment}, extents={self.extent_divisibility}, strides={self.stride_divisibility})"
        )


@lru_cache(maxsize=SPECIALIZATIONS)
def _classify(shape: tuple[int, ...], byte_strides: tuple[int, ...], itemsize: int, alignment: int) -> Layout:
    """The layout of storage holding `shape`, whose elements of `itemsize` bytes lie `byte_strides` apart, with its base
    aligned to `alignment` bytes. Memoized on these values, which every call of a loop repeats."""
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
    )


def layout_of(argument: np.ndarray | Tensor) -> Layout:
    """The layout of an array of any dtype and shape: a host array's, read from its strides and data address, or a
    device tensor's, read from its view. A device tensor's storage is allocated at least 16-byte aligned, so its byte
    offset alone sets its alignment."""
    if isinstance(argument, np.ndarray):
        return _classify(argument.shape, argument.strides, argument.itemsize, math.gcd(argument.ctypes.data, ALIGNMENT))
    view = argument.view
    return _classify(view.shape, view.byte_strides, view.itemsize, math.gcd(view.byte_offset, ALIGNMENT))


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


@cache
def assertions_of[**P, R](function: Callable[P, R]) -> Mapping[str, tuple[Assertion, ...]]:
    """The layout assertions each parameter of `function` declares in its `Annotated` metadata, by name. A parameter
    that declares none is absent."""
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
