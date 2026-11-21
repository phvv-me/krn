from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._hermite_next import _hermite_next
from ._hermite_start import _hermite_start


@operation
def _hermite_p[F: fp](n: i32 | int, x: F) -> F:
    """The orthonormal Hermite function p_n(x) = H_n(x) / sqrt(2**n n! sqrt(pi)) of weight e**(-x**2)."""
    previous = x * 0.0
    current = _hermite_start(x)
    k = x * 0.0
    for _ in range(n):
        following = _hermite_next(k, x, current, previous)
        previous = current
        current = following
        k = k + 1.0
    return current


@operation
def _hermite_root[F: fp](n: i32 | int, nf: F, position: F) -> F:
    """The zero of H_n at the ascending position `position` (0 based). The zeros are symmetric, so the magnitude comes
    from the Plancherel-Rotach start sqrt(2n+1) cos(phi), where phi - sin(2 phi) / 2 = (4k - 1) pi / (4n + 2) for the
    k-th zero from the outside (solved by forty Newton steps from pi / 2, where the function is convex), then thirty
    Newton steps on p_n whose slope is sqrt(2n) p_(n-1). The middle zero of an odd n is zero."""
    last = nf - 1.0
    outer = math.where(position < last - position, position, last - position)
    k = outer + 1.0
    c = (4.0 * k - 1.0) * 3.141592653589793 / (4.0 * nf + 2.0)
    phi = nf * 0.0 + 1.5707963267948966
    for _ in range(40):
        phi = phi - (phi - math.sin(2.0 * phi) * 0.5 - c) / (1.0 - math.cos(2.0 * phi))
    x = math.sqrt(2.0 * nf + 1.0) * math.cos(phi)
    slope_scale = math.sqrt(2.0 * nf)
    for _ in range(30):
        x = x - _hermite_p(n, x) / (slope_scale * _hermite_p(n - 1, x))
    return math.where(2.0 * position < last, -x, math.where(2.0 * position == last, x * 0.0, x))
