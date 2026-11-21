from typing import overload

from ..._internals.operation import compose, operation
from ...compiler.dtypes import INTEGERS
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...types import i32, u32
from ...types.numbers.floating import fp
from ...types.numbers.integer import Integer, i8, i8x4, i16, i16x2, i64, u8, u8x4, u16, u16x2, u64
from ...types.numbers.scalar import Scalar
from ._general import _general
from ._operand_sets import FLOATS
from .absolute_difference import absolute_difference


@overload
def abs_diff(a: i8x4, b: i8x4) -> u8x4: ...


@overload
def abs_diff(a: u8x4, b: u8x4) -> u8x4: ...


@overload
def abs_diff(a: i16x2, b: i16x2) -> u16x2: ...


@overload
def abs_diff(a: u16x2, b: u16x2) -> u16x2: ...


@overload
def abs_diff(a: i32, b: i32) -> u32: ...


@overload
def abs_diff(a: u32, b: u32) -> u32: ...


@overload
def abs_diff(a: i8, b: i8) -> u8: ...


@overload
def abs_diff(a: i16, b: i16) -> u16: ...


@overload
def abs_diff(a: i64, b: i64) -> u64: ...


@overload
def abs_diff(a: Integer, b: Integer) -> Integer: ...


@overload
def abs_diff[F: fp](a: F, b: F) -> F: ...


@compose(_general("abs_diff", absolute_difference), Target, operands=INTEGERS | FLOATS)
@operation
def abs_diff(a: Scalar, b: Scalar) -> Scalar:
    """Magnitude of a - b, exact: a signed pair gives an unsigned result of the same width, and packed signed lanes
    give unsigned lanes.

    .. versionadded:: 0.0.1

    Supported on (generated):
        NVIDIA: sm_80+ composed (8 instructions), 4 of 16 operand types native
        Apple: apple_m1+ composed (8 instructions), 5 of 16 operand types native or refused
        AMD: gfx942+ composed (136 instructions)
        CPU: avx2+ composed (136 instructions)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    intercepted_by_capture("math.abs_diff")
