"""The sets of operand types, and the bit patterns, that the rows of `krn.math` are registered over."""

from collections.abc import Callable, Sequence

from ..._internals.operation import FLOAT32_64, FloatFamily
from ...compiler.dtypes import (
    BF16,
    BF16X2,
    F16,
    F16X2,
    F32,
    F64,
    I8X4,
    I16X2,
    I32,
    I64,
    INTEGERS,
    PY_FLOAT,
    PY_INT,
    U1,
    U8,
    U8X4,
    U16,
    U16X2,
    U32,
    U64,
    Dtype,
    sint,
    uint,
)
from ...compiler.ir import Expr
from ...errors import Span
from ...facts.targets import NV, Apple, Feature

type Shape = tuple[int, ...] | None


type Lanes = Callable[[Sequence[Expr], Span], Expr]


PACKED = frozenset({I8X4, U8X4, I16X2, U16X2})


UNSIGNED_PACKED = frozenset({U8X4, U16X2})


EIGHT_BIT = frozenset({sint(8), uint(8)})


SIXTEEN_BIT = frozenset({sint(16), uint(16)})


FLOATS = frozenset({F16, BF16, F32, F64})


NUMBERS = INTEGERS | FLOAT32_64 | {PY_INT, PY_FLOAT}


PACKED_LANES = frozenset({Feature.PACKED_LANES})


ABSOLUTE_RESULT = {I8X4: U8X4, I16X2: U16X2}  # the unsigned word that holds the absolute difference of a signed word


PACKED_FLOAT = frozenset({F16X2, BF16X2})


UNSIGNED = frozenset({U1, U8, U16, U32, U64})


SIGNED = frozenset(INTEGERS - UNSIGNED)


BIT_SPREAD_OPERANDS = frozenset({U8, U16, U32})


WIDER = {U8: U16, U16: U32, U32: U64}


NARROWER = {U16: U8, U32: U16, U64: U32}


# The mask-and-shift steps of Morton codes from the bit-hacks page
# (https://graphics.stanford.edu/~seander/bithacks.html#InterleaveBMN), as (shift, mask) pairs. A spread widens an
# n-bit value to 2n bits by `x = (x | x << shift) & mask` for each step in order. A compaction, its inverse, takes the
# even bits of a 2n-bit word back into n bits by `x = (x | x >> shift) & mask` in order, and its first step has shift
# 0. Each table is keyed by the n-bit type.
BIT_SPREAD: dict[Dtype, tuple[tuple[int, int], ...]] = {
    U8: ((4, 0x0F0F), (2, 0x3333), (1, 0x5555)),
    U16: ((8, 0x00FF00FF), (4, 0x0F0F0F0F), (2, 0x33333333), (1, 0x55555555)),
    U32: (
        (16, 0x0000FFFF0000FFFF),
        (8, 0x00FF00FF00FF00FF),
        (4, 0x0F0F0F0F0F0F0F0F),
        (2, 0x3333333333333333),
        (1, 0x5555555555555555),
    ),
}


BIT_COMPACTION: dict[Dtype, tuple[tuple[int, int], ...]] = {
    U8: ((0, 0x5555), (1, 0x3333), (2, 0x0F0F), (4, 0x00FF)),
    U16: ((0, 0x55555555), (1, 0x33333333), (2, 0x0F0F0F0F), (4, 0x00FF00FF), (8, 0x0000FFFF)),
    U32: (
        (0, 0x5555555555555555),
        (1, 0x3333333333333333),
        (2, 0x0F0F0F0F0F0F0F0F),
        (4, 0x00FF00FF00FF00FF),
        (8, 0x0000FFFF0000FFFF),
        (16, 0x00000000FFFFFFFF),
    ),
}


BIT_FIELD_OPERANDS = frozenset({U32, I32, U64, I64, PY_INT})


BIT_INSERT_OPERANDS = frozenset({U32, U64, PY_INT})


BIT_WORD_OPERANDS = frozenset({U32, PY_INT})


DOT_OPERANDS = frozenset({I32, U32, PY_INT})


_elementwise = FloatFamily("elementwise", NV, Apple)
