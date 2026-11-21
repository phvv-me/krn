from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._carlson_rd import _carlson_rd
from ._carlson_rf import _carlson_rf
from .ellipe import ellipe


@operation
def _second_reduced[F: fp](phi: F, m: F) -> F:
    """E(phi | m) for |phi| <= pi / 2: sin(phi) RF(...) - (m / 3) sin(phi)**3 RD(...), with the RF and RD arguments of
    the first kind."""
    s = math.sin(phi)
    c = math.cos(phi)
    x = c * c
    y = 1.0 - m * s * s
    return s * _carlson_rf(x, y, 1.0 + m * 0.0) - (m / 3.0) * s * s * s * _carlson_rd(x, y, 1.0 + m * 0.0)


@Binary
@operation
def ellipeinc[F: fp](phi: F, m: F) -> F:
    """The incomplete elliptic integral of the second kind E(phi | m) = integral of sqrt(1 - m sin(t)**2) from 0 to phi,
    for 0 <= m <= 1. The period pi is reduced first, so any finite phi works; a NaN gives NaN."""
    periods = math.floor(phi / 3.141592653589793 + 0.5)
    reduced = phi - periods * 3.141592653589793
    return _second_reduced(reduced, m) + 2.0 * periods * ellipe(m)
