from collections.abc import Sequence

from ..._internals.operation import operation
from ...frontend.declarations import intercepted_by_capture
from ...types.numbers.floating import fp


@operation
def chebval[F: fp](x: F, c: Sequence[float]) -> F:
    """The Chebyshev series c[0] T0(x) + ... + c[n] Tn(x), as numpy's chebval.

    The coefficients are a tuple of 2 or more written at the call, as in `chebval(x, (1.0, 0.5, 0.25))`, and x lies
    in [-1, 1]. The call is captured as Clenshaw's recurrence b(k) = c[k] + 2 x b(k+1) - b(k+2) in the arithmetic of
    the kernel, two products and two sums a coefficient, each coefficient a literal of the type of x.
    """
    intercepted_by_capture("krn.math.chebval")
