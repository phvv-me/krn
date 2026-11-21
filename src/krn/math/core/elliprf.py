"""The elliptic integrals and Jacobi elliptic functions of scipy.special, as plain krn code. The complete integrals come
from the arithmetic-geometric mean; the incomplete ones and the Carlson forms (elliprc, elliprd, elliprf, elliprg,
elliprj) use Carlson's duplication algorithms with a fixed count of rounds, which converge geometrically (a factor of
four per round), so twelve rounds reach float32 precision. ellipj uses the Landen descent of Abramowitz and Stegun 16.4,
unrolled over six levels.

Measured on apple_m4 in float32 against scipy float64, as the maximum relative error over a seeded grid (the tests
assert the same metric with an absolute floor of 1e-6): ellipk 2.0e-7 on m in [0, 0.999] (test bound 1e-5); ellipe
4.0e-7 (1e-5); ellipkm1 2.4e-7 on p in [1e-6, 1] (1e-5); ellipkinc 9.3e-7 and ellipeinc 9.4e-7 on phi in [-3, 3] (1e-5);
elliprf 3.1e-7, elliprd 4.5e-7, elliprc 2.9e-7, elliprj 4.0e-7 on [0.01, 5] (1e-5); elliprg 1.4e-6 (5e-6); ellipj sn
9.6e-5 on u in [0, 5], m in [0, 0.999] (2e-4), and cn with an absolute error of 6e-7 (relative bound 3e-4)."""

from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._carlson_rf import _carlson_rf


@operation
def elliprf[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RF(x, y, z), for x, y, z >= 0; a negative argument gives NaN, and the integral diverges to infinity
    when two of them are zero."""
    two_zero = ((x == 0.0) and (y == 0.0)) or ((x == 0.0) and (z == 0.0)) or ((y == 0.0) and (z == 0.0))
    value = math.where(two_zero, x * 0.0 + math.inf, _carlson_rf(x, y, z))
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0), value, math.nan)
