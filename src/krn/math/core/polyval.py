from collections.abc import Sequence

from ..._internals.operation import operation
from ...frontend.declarations import intercepted_by_capture
from ...types.numbers.floating import fp


@operation
def polyval[F: fp](x: F, c: Sequence[float]) -> F:
    """The polynomial c[0] + c[1] x + ... + c[n] x**n, as numpy.polynomial.polynomial.polyval.

    The coefficients are a tuple of 2 or more written at the call, the constant term first, as in
    `polyval(x, (1.0, 0.5, 0.25))`, or a module constant that names one. The call is captured as Horner's rule,
    (c[n] x + c[n-1]) x + ..., one fused multiply-add a coefficient for an f32 or an f64, so each step rounds
    once, and one product and one sum for another type. Each coefficient is a literal of the type of x.
    """
    intercepted_by_capture("krn.math.polyval")
