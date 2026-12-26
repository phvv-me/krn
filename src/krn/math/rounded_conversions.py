from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import f32, fp
from ..types.numbers.integer import Integer, u32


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
def counted_nearest[I: Integer, N: fp](whole: I, to: type[N], lowest: float, highest: float) -> N:
    """The value of the float type `to` nearest the integer `whole`, through float32."""
    wide = whole.to(f32)
    back = math.fmax(math.fmin(wide, highest), lowest).to(whole.dtype)
    above = wide > highest or (wide >= lowest and back > whole)
    inexact = above or wide < lowest or back < whole
    bits = math.bitcast(wide, u32)
    toward = bits - 1 if (wide > 0.0) == above else bits + 1
    return math.bitcast(toward if inexact and (bits & 1) == 0 else bits, f32).to(to)
