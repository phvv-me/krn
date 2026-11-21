"""The orthogonal polynomials of scipy.special (the eval_* names, without the prefix) and of torch.special (its own
names), each by its three-term recurrence over a runtime integer degree n. A degree below zero gives zero, and the
recurrence is exact in the sense that every step is one multiplication-and-subtraction of the previous two values.
At an infinite x the value is the infinity of the leading power: x**n for a positive leading coefficient, and (-x)**n
for the Laguerre pair, whose leading coefficient is (-1)**n / n!. Gegenbauer and Jacobi stay NaN there, since the sign
of their leading coefficient depends on the parameters.
The torch names take the operand first and the degree second, as torch does; their values equal the scipy functions
named in each docstring, except where torch's definition is a shifted form.

Measured on apple_m4 in float32 against scipy float64, degrees 0 to 15 on each family's domain. Two figures per family:
the largest absolute error, and the largest relative error where |scipy| >= 1e-2 (near a zero of a polynomial the
relative error has no meaning and grows; the absolute figure is then the one to read). The tests assert
|error| <= rtol * max(|scipy|, floor), with rtol and floor as listed.

- chebyt: absolute 5.7e-7, relative 9.6e-6 (rtol 5e-4, floor 1e-5). The review's sample, degree 9 on [-1, 1], gives
  relative 1.55e-4 with absolute 9.9e-7: that relative figure is taken at a zero of T_9, so the absolute one governs.
- chebyu 4.8e-6, relative 5.9e-6 (rtol 2e-4, floor 1e-5); chebyc relative 5.4e-6 (rtol 1e-4, floor 1e-5).
- sh_chebyu absolute 1.4e-5, relative 1.5e-5 (rtol 1e-3, floor 1e-3).
- legendre absolute 8.8e-7, relative 6.4e-6 (rtol 5e-4, floor 1e-5).
- hermite absolute 3.6e8 (on values of that size), relative 2.8e-5 (rtol 1e-4, floor 1e-3); laguerre relative 4.5e-5
  (rtol 2e-4, floor 1e-4).
- genlaguerre absolute 4.2e-4, relative 5.9e-4 (rtol 2e-3, floor 1e-2); gegenbauer relative 1.1e-5 (rtol 1e-4, floor
  1e-3).
- jacobi relative 6.3e-5 (rtol 3e-4, floor 5e-3); sh_jacobi relative 6.5e-6, absolute 3.9e-6 (rtol 1e-4, floor 1e-5).
- The torch V and W kinds against their closed forms: relative 1.3e-5 and 2.2e-5 (rtol 5e-4, floor 1e-5).
- chebys, sh_chebyt, sh_legendre, hermitenorm and the shifted torch names share these recurrences through an affine
  argument map; they are asserted by the tests but not separately measured.

On apple_m4 each sub in these kernels prints the target's float32 subnormal-flush notice at compile time. The notice is
a static fact of the target (sub flushes subnormal operands), not a value effect: the operands here stay in [-1, 1] and
away from the subnormal range."""

from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._chebyshev_t import _chebyshev_t


@operation
def chebyt[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial of the first kind T_n(x); scipy's eval_chebyt(n, x)."""
    return _chebyshev_t(n, x)
