"""A polynomial and a Chebyshev series of coefficients written at the call.

These are the blocks the bodies of `krn.math` share for their fits: one place decides how every polynomial of the
library is evaluated. The kernel compiler writes a call out as the arithmetic of the calling kernel (`Capture.
polyval_call`, `Capture.chebval_call`), so a coefficient is a literal of the type of x, the value is read once, and a
half precision body that uses them still computes in half precision. The names and the order of the arguments are
those of `numpy.polynomial`.
"""

from collections.abc import Sequence

from krn._internals.operation import operation
from krn.frontend.declarations import intercepted_by_capture
from krn.types.numbers.floating import fp


@operation
def polyval[F: fp](x: F, c: Sequence[float]) -> F:
    """The polynomial c[0] + c[1] x + ... + c[n] x**n, as numpy.polynomial.polynomial.polyval.

    The coefficients are a tuple of 2 or more written at the call, the constant term first, as in
    `polyval(x, (1.0, 0.5, 0.25))`. The call is captured as Horner's rule in the arithmetic of the kernel,
    (c[n] x + c[n-1]) x + ..., one product and one sum a coefficient, each coefficient a literal of the type of x.
    """
    intercepted_by_capture("krn.math.polyval")


@operation
def chebval[F: fp](x: F, c: Sequence[float]) -> F:
    """The Chebyshev series c[0] T0(x) + ... + c[n] Tn(x), as numpy's chebval.

    The coefficients are a tuple of 2 or more written at the call, as in `chebval(x, (1.0, 0.5, 0.25))`, and x lies
    in [-1, 1]. The call is captured as Clenshaw's recurrence b(k) = c[k] + 2 x b(k+1) - b(k+2) in the arithmetic of
    the kernel, two products and two sums a coefficient, each coefficient a literal of the type of x.
    """
    intercepted_by_capture("krn.math.chebval")
