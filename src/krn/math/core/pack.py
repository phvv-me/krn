from typing import overload

from ..._internals.operation import Services, compose, operation
from ...compiler.dtypes import U32, packed
from ...compiler.ir import Const, Expr, Op
from ...errors import CaptureError, Span
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...types.numbers.integer import Integer, Packed, i8, i8x4, i16, i16x2, u8, u8x4, u16, u16x2
from ._operand_sets import EIGHT_BIT, SIXTEEN_BIT, Shape
from ._scalars_only import _scalars_only


def _pack(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """Four 8-bit lanes, or two 16-bit lanes, into one word, the first lane lowest."""
    _scalars_only("pack", shape, span)
    lane = operands[0].dtype
    if len(operands) != 32 // lane.bits:
        raise CaptureError(span, f"pack takes {32 // lane.bits} {lane} lanes, got {len(operands)}")
    word: Expr | None = None
    for index, value in enumerate(operands):
        bits = lower.lane_bits(lower.coerce(value, lane), lane)
        part = lower.binary(Op.AND, bits, Const(U32, (1 << lane.bits) - 1, span=span))
        if index:
            part = lower.binary(Op.SHL, part, Const(U32, index * lane.bits, span=span))
        word = part if word is None else lower.binary(Op.OR, word, part)
    assert word is not None  # a packed word has at least two lanes
    return lower.convert(packed(lane), word)


@overload
def pack(a: i8, b: i8, c: i8, d: i8) -> i8x4: ...


@overload
def pack(a: u8, b: u8, c: u8, d: u8) -> u8x4: ...


@overload
def pack(a: i16, b: i16) -> i16x2: ...


@overload
def pack(a: u16, b: u16) -> u16x2: ...


@compose(_pack, Target, operands=EIGHT_BIT)
@compose(_pack, Target, operands=SIXTEEN_BIT)
@operation
def pack(a: Integer, b: Integer, c: Integer | None = None, d: Integer | None = None) -> Packed:
    """Four 8-bit lanes, or two 16-bit lanes, into one word, the first lane lowest.

    Supported on (generated):
        Native on every target
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.pack")
