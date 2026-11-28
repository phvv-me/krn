from typing import overload

from ...types.numbers.integer import i8, i8x4, i16, i16x2, i64, u8, u8x4, u16x2
from ...types.numbers.scalar import Scalar
from ._base import INTEGERS, Integer, Target, compose, fp, i32, intercepted_by_capture, operation, u16, u32, u64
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
    """Magnitude of a - b, exact: a signed pair gives an unsigned result of the same width, and packed signed lanes give
    unsigned lanes."""
    intercepted_by_capture("math.abs_diff")
