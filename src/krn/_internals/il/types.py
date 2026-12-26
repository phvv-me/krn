from enum import StrEnum, auto
from typing import TypeGuard

from ...compiler.dtypes import I32, PY_INT, U1, Dtype
from ..dataclass import node


class Stage(StrEnum):
    """The three legal sets of nodes of one IL, each checked by its verifier (`il.verify`)."""

    PORTABLE = auto()
    PLANNED = auto()
    LEGAL = auto()


class Space(StrEnum):
    """Where a pointer points."""

    GLOBAL = auto()
    SHARED = auto()
    LOCAL = auto()
    CONSTANT = auto()


class Level(StrEnum):
    """Who executes the iterations of a `for`."""

    GRID = auto()
    BLOCK = auto()
    GROUP = auto()
    ELEMENTS = auto()
    SERIAL = auto()

    @property
    def distributed(self) -> bool:
        return self in (Level.GRID, Level.BLOCK, Level.GROUP)


class TileLayout(StrEnum):
    """How a tile's elements spread over a block's threads: the planner reads it, the portable stage only records it."""

    CYCLIC = auto()
    BLOCKED = auto()
    FRAGMENT = auto()


class FragRole(StrEnum):
    """Which operand of a matrix product a fragment is: the left, the right or the accumulator. `AT` and `BT` are the
    left and right operands read where they lie transposed, so their element (r, c) is at `c * stride + r`. `SA`
    and `SB` are the block scales of the left and right operands: one row of A, or one column of B, a block of k a
    column."""

    A = auto()
    AT = auto()
    B = auto()
    BT = auto()
    C = auto()
    SA = auto()
    SB = auto()


@node
class VecType:
    """`n` consecutive elements of `dtype` moved or held as one value."""

    n: int
    dtype: Dtype

    def __str__(self) -> str:
        return f"vec<{self.n}, {self.dtype}>"


@node
class PtrType:
    """A pointer to elements of `dtype` in `space`."""

    space: Space
    dtype: Dtype

    def __str__(self) -> str:
        return f"ptr<{self.space}, {self.dtype}>"


@node
class TileType:
    """Portable only: a block-cooperative value of fixed `shape`. Every extent is a constant."""

    dtype: Dtype
    shape: tuple[int, ...]
    layout: TileLayout = TileLayout.CYCLIC

    def __str__(self) -> str:
        shape = ", ".join(map(str, self.shape))
        return (
            f"tile<{self.dtype}, [{shape}]>"
            if self.layout is TileLayout.CYCLIC
            else (f"tile<{self.dtype}, [{shape}], {self.layout}>")
        )


@node
class ViewType:
    """Portable only: a strided view of `rank` axes over memory in `space`: a pointer, the extent and the stride of
    each axis, and an element offset (what `MakeView` builds from a tensor's flattened parameters)."""

    space: Space
    dtype: Dtype
    rank: int

    def __str__(self) -> str:
        return f"view<{self.space}, {self.dtype}, {self.rank}>"


@node
class FragType:
    """Planned: a `rows` by `cols` block of a matrix product held by the lanes of one group. Its lane layout is left
    open; the legal stage fixes it with a `VendorType`. `space` is the memory an operand is loaded from, which a unit
    that reads it as it multiplies is told."""

    role: FragRole
    rows: int
    cols: int
    dtype: Dtype
    space: Space | None = None

    def __str__(self) -> str:
        origin = "" if self.space is None else f", {self.space}"
        return f"frag<{self.role}, {self.rows}, {self.cols}, {self.dtype}{origin}>"


@node
class VendorType:
    """Legal: a type a vendor names, such as `nv.mma_a` or `apple.simdgroup_matrix`, with its element and shape."""

    name: str
    dtype: Dtype
    shape: tuple[int, ...] = ()

    def __str__(self) -> str:
        shape = ", ".join(map(str, self.shape))
        return f"{self.name}<{self.dtype}" + (f", [{shape}]>" if self.shape else ">")


@node
class FactType:
    """A compile-time fact that is not a number: an enum member such as `MatrixUnit.SIMDGROUP_8X8`. `name` is the enum's
    class. Such a value only feeds a comparison, which the constants pass folds."""

    name: str

    def __str__(self) -> str:
        return f"fact<{self.name}>"


type Type = Dtype | VecType | PtrType | TileType | ViewType | FragType | VendorType | FactType

INDEX = I32
BOOL = U1


def element(type_: Type) -> Dtype:
    """The scalar dtype under a type: a scalar's own, the element of a vector, tile, view, pointer or fragment."""
    match type_:
        case Dtype():
            return type_
        case FactType():
            raise TypeError(f"{type_} is a compile-time fact and has no element dtype")
        case _:
            return type_.dtype


def is_integral(type_: Type) -> TypeGuard[Dtype]:
    """Whether a type is a scalar integer, a bool and a Python int included, which the folds compute exactly."""
    return isinstance(type_, Dtype) and (type_.is_int or type_ == PY_INT)


def is_shared(type_: Type) -> bool:
    """Whether a type is a pointer into the memory that a block shares."""
    return isinstance(type_, PtrType) and type_.space is Space.SHARED


def with_dtype(type_: Type, dtype: Dtype) -> Type:
    """The same shape of value over another dtype: a comparison of tiles is a tile of booleans."""
    match type_:
        case VecType():
            return VecType(type_.n, dtype)
        case TileType():
            return TileType(dtype, type_.shape, type_.layout)
        case Dtype():
            return dtype
        case _:
            raise TypeError(f"{type_} has no elementwise form over another dtype")
