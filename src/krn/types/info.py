import math
from typing import TYPE_CHECKING, overload

from .._internals.dataclass import value
from ..compiler import dtypes
from .numbers.floating import FloatingPoint
from .numbers.integer import Integer
from .numbers.scalar import Scalar

if TYPE_CHECKING:
    from ..compiler.dtypes import Dtype


@value
class IntInfo:
    """The limits of an integer type: `max` is the largest value and `min` the smallest."""

    bits: int
    min: int
    max: int


@value
class FloatInfo:
    """The limits of a float type. `eps` is the gap from 1 to the next float, `tiny` the smallest normal float and
    `resolution` the decimal precision numpy reports (10 to the minus the digits of eps)."""

    bits: int
    min: float
    max: float
    eps: float
    tiny: float
    resolution: float

    @property
    def emax(self) -> int:
        """Unbiased binary exponent of the largest finite value."""
        return math.frexp(self.max)[1] - 1


@overload
def info(dtype: type[FloatingPoint]) -> FloatInfo: ...
@overload
def info(dtype: type[Integer]) -> IntInfo: ...
@overload
def info(dtype: Dtype) -> IntInfo | FloatInfo: ...
def info(dtype: type[Scalar] | Dtype) -> IntInfo | FloatInfo:
    """The limits of an integer or a float type, such as `T.info(T.f16).max` or `T.info(T.u8).max`."""
    element = dtypes.as_dtype(dtype)
    if element.is_float:
        return _float_info(element)
    if element.is_int:
        return _int_info(element)
    raise TypeError(f"T.info takes an integer or a float type, and {element} is neither")


def _float_info(element: Dtype) -> FloatInfo:
    """An unsigned float (e8m0) has no negative values and no subnormals, so `min` is its smallest value, 2 to the minus
    bias, rather than the negative of `max`."""
    top = element.max_finite
    eps = 2.0**-element.man
    bias = 2 ** (element.bits - element.man - int(element.signed) - 1) - 1 + element.fnuz
    if element.signed:
        smallest = 2.0 ** (1 - bias)
        return FloatInfo(bits=element.bits, min=-top, max=top, eps=eps, tiny=smallest, resolution=_resolution(eps))
    return FloatInfo(bits=element.bits, min=2.0**-bias, max=top, eps=eps, tiny=2.0**-bias, resolution=_resolution(eps))


def _resolution(eps: float) -> float:
    """numpy's resolution: ten to the minus the whole digits of eps."""
    return 10.0 ** -int(-math.log10(eps))


def _int_info(element: Dtype) -> IntInfo:
    if element.kind is dtypes.Kind.SINT:
        return IntInfo(bits=element.bits, min=-(1 << (element.bits - 1)), max=(1 << (element.bits - 1)) - 1)
    return IntInfo(bits=element.bits, min=0, max=(1 << element.bits) - 1)
