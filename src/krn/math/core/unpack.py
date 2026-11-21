from typing import overload

from ..._internals.operation import Services, compose, operation
from ...compiler.dtypes import U32
from ...compiler.ir import Const, Expr, Op
from ...errors import Span
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...types.numbers.integer import Integer, Packed, i8, i8x4, i16, i16x2, u8, u8x4, u16, u16x2
from ._operand_sets import PACKED, Shape
from ._scalars_only import _scalars_only


def _unpack(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> tuple[Expr, ...]:
    """The lanes of a packed word, the first lane lowest, each as its lane type."""
    _scalars_only("unpack", shape, span)
    (word,) = operands
    lane = word.dtype.lane
    assert lane is not None  # the rows take only the packed integer words
    bits = lower.convert(U32, word)
    lanes: list[Expr] = []
    for index in range(word.dtype.lanes):
        part = bits if index == 0 else lower.binary(Op.SHR, bits, Const(U32, index * lane.bits, span=span))
        masked = lower.binary(Op.AND, part, Const(U32, (1 << lane.bits) - 1, span=span))
        lanes.append(lower.lane_value(masked, lane))
    return tuple(lanes)


@overload
def unpack(x: i8x4) -> tuple[i8, i8, i8, i8]: ...


@overload
def unpack(x: u8x4) -> tuple[u8, u8, u8, u8]: ...


@overload
def unpack(x: i16x2) -> tuple[i16, i16]: ...


@overload
def unpack(x: u16x2) -> tuple[u16, u16]: ...


@compose(_unpack, Target, operands=PACKED)
@operation
def unpack(x: Packed) -> tuple[Integer, ...]:
    """The lanes of a packed word, the first lane lowest; `x.lanes` reads the same lanes.

    Supported on (generated):
        Native on every target
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.unpack")
