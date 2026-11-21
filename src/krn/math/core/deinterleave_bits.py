from typing import overload

from ..._internals.operation import Services, compose, operation
from ...compiler.dtypes import U16, U32, U64
from ...compiler.ir import Const, Expr, Op
from ...errors import Span
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...frontend.tile import Rank, Tile
from ...types import u32
from ...types.numbers.integer import u8, u16, u64
from ._bit_steps import _bit_steps
from ._operand_sets import BIT_COMPACTION, NARROWER, Shape


def _deinterleave_bits(lower: Services, operands: tuple[Expr, ...], _shape: Shape, span: Span) -> tuple[Expr, ...]:
    """The even bits and the odd bits of the word, each compacted into the narrower type."""
    (word,) = operands
    narrow = NARROWER[word.dtype]
    odd = lower.binary(Op.SHR, word, Const(word.dtype, 1, span=span))
    return tuple(
        lower.convert(narrow, _bit_steps(lower, bits, BIT_COMPACTION[narrow], False, span)) for bits in (word, odd)
    )


@overload
def deinterleave_bits(x: u16) -> tuple[u8, u8]: ...


@overload
def deinterleave_bits(x: u32) -> tuple[u16, u16]: ...


@overload
def deinterleave_bits(x: u64) -> tuple[u32, u32]: ...


@overload
def deinterleave_bits[D: Rank](x: Tile[u16, D]) -> tuple[Tile[u8, D], Tile[u8, D]]: ...


@overload
def deinterleave_bits[D: Rank](x: Tile[u32, D]) -> tuple[Tile[u16, D], Tile[u16, D]]: ...


@overload
def deinterleave_bits[D: Rank](x: Tile[u64, D]) -> tuple[Tile[u32, D], Tile[u32, D]]: ...


@compose(_deinterleave_bits, Target, operands=frozenset({U16, U32, U64}))
@operation
def deinterleave_bits(
    x: u16 | u32 | u64 | Tile[u16] | Tile[u32] | Tile[u64],
) -> (
    tuple[u8, u8]
    | tuple[u16, u16]
    | tuple[u32, u32]
    | tuple[Tile[u8], Tile[u8]]
    | tuple[Tile[u16], Tile[u16]]
    | tuple[Tile[u32], Tile[u32]]
):
    """The even bits and the odd bits of `x` as a pair: element 0 holds bits 0, 2, 4, ... and element 1 holds bits 1, 3,
    5, ..., each in the narrower type. A u16 gives two u8, a u32 two u16 and a u64 two u32, on scalars and tiles alike.
    The inverse of `interleave_bits`, and every bit pattern is in the domain.

    Supported on:
        every target: the compaction that undoes the spread of `interleave_bits`, in shift, or and mask steps; Apple's
        `air.deinterleave` is not lowered by the M4 Pro's compiler, so Apple takes this route too

    """
    intercepted_by_capture("math.deinterleave_bits")
