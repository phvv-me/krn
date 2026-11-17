"""The conversions of `x.to(T, mode)`: a conversion that must round, rounded toward the side its mode names.

A conversion rounds in 3 places: a float to an integer, a float to a float that does not hold it, and an integer to a
float with fewer bits than the integer. `x.to(T)` truncates in the first and rounds to nearest in the other 2; a mode
(`T.rn`, `T.rd`, `T.ru`, `T.rz`) names another side, and `T.ra`, ties away from zero, names one only for a float to an
integer. A float becomes whole on its side before it converts. A float or an integer that becomes a float converts to
nearest and steps one float where the nearest one lies on the wrong side, which the conversion back shows exactly: a
value of the narrower type is always a value of the wider one. Capture inlines each kernel here by name
(`rounded_convert` in `compiler/capture.py`); none is public.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import f32, fp
from ..types.numbers.integer import Integer, u32


@kernel
def whole_down[F: fp](x: F) -> F:
    return math.floor(x)


@kernel
def whole_up[F: fp](x: F) -> F:
    return math.ceil(x)


@kernel
def whole_even[F: fp](x: F) -> F:
    return math.rint(x)


@kernel
def whole_away[F: fp](x: F) -> F:
    return math.round_away(x)


@kernel
def float_down[W: fp, N: fp](wide: W, to: type[N]) -> N:
    """The largest value of the float type `to` not above `wide`."""
    near = wide.to(to)
    return math.nextafter(near, -math.inf) if near.to(wide.dtype) > wide else near


@kernel
def float_up[W: fp, N: fp](wide: W, to: type[N]) -> N:
    """The smallest value of the float type `to` not below `wide`."""
    near = wide.to(to)
    return math.nextafter(near, math.inf) if near.to(wide.dtype) < wide else near


@kernel
def float_inward[W: fp, N: fp](wide: W, to: type[N]) -> N:
    """The value of the float type `to` on the side of zero of `wide`."""
    return float_down(wide, to) if wide > 0.0 else float_up(wide, to)


@kernel
def counted_down[I: Integer, N: fp](whole: I, to: type[N], lowest: float, highest: float) -> N:
    """The largest value of the float type `to` not above the integer `whole`.

    `lowest` and `highest` are the ends of that type inside the integer's range. A nearest value past one of them
    lies past the integer, and any other converts back exactly. The value converted back is held between them, since
    a float outside an integer's range has no defined conversion: a float type narrower than the integer gives an
    infinity of either sign."""
    near = whole.to(to)
    back = math.fmax(math.fmin(near, highest), lowest).to(whole.dtype)
    return math.nextafter(near, -math.inf) if near > highest or (near >= lowest and back > whole) else near


@kernel
def counted_up[I: Integer, N: fp](whole: I, to: type[N], lowest: float, highest: float) -> N:
    """The smallest value of the float type `to` not below the integer `whole`.

    `lowest` and `highest` are the ends `counted_down` takes."""
    near = whole.to(to)
    back = math.fmax(math.fmin(near, highest), lowest).to(whole.dtype)
    return math.nextafter(near, math.inf) if near < lowest or (near <= highest and back < whole) else near


@kernel
def counted_inward[I: Integer, N: fp](whole: I, to: type[N], lowest: float, highest: float) -> N:
    """The value of the float type `to` on the side of zero of the integer `whole`."""
    return counted_down(whole, to, lowest, highest) if whole > 0 else counted_up(whole, to, lowest, highest)


@kernel
def counted_nearest[I: Integer, N: fp](whole: I, to: type[N], lowest: float, highest: float) -> N:
    """The value of the float type `to` nearest the integer `whole`, through float32.

    The float32 the integer converts to may have rounded, and is then made odd: its last bit set says the integer lies
    beside it, so the narrowing rounds as the integer itself would, never onto a tie the integer was not on (Boldo and
    Melquiond, 2008). `lowest` and `highest` are the ends of float32 inside the integer's range."""
    wide = whole.to(f32)
    back = math.fmax(math.fmin(wide, highest), lowest).to(whole.dtype)
    above = wide > highest or (wide >= lowest and back > whole)
    inexact = above or wide < lowest or back < whole
    bits = math.bitcast(wide, u32)
    toward = math.where((wide > 0.0) == above, bits - 1, bits + 1)  # the float32 next toward the integer
    return math.bitcast(math.where(inexact and (bits & 1) == 0, toward, bits), f32).to(to)
