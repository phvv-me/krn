from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._carlson_rf import _carlson_rf
from .ellipk import ellipk


@operation
def _incomplete_reduced[F: fp](phi: F, m: F) -> F:
    """F(phi | m) for |phi| <= pi / 2: sin(phi) RF(cos**2 phi, 1 - m sin**2 phi, 1)."""
    s = math.sin(phi)
    c = math.cos(phi)
    return s * _carlson_rf(c * c, 1.0 - m * s * s, 1.0 + m * 0.0)


@Binary
@operation
def ellipkinc[F: fp](phi: F, m: F) -> F:
    """The incomplete elliptic integral of the first kind F(phi | m) = integral of dt / sqrt(1 - m sin(t)**2) from 0 to
    phi, for m <= 1; any larger m gives NaN. The period pi is reduced first, so any finite phi works, and F(0 | m) is
    zero even at m = 1, where K is infinite; a NaN gives NaN."""
    periods = math.floor(phi / 3.141592653589793 + 0.5)
    reduced = phi - periods * 3.141592653589793
    value = _incomplete_reduced(reduced, m) + math.where(periods == 0.0, phi * 0.0, 2.0 * periods * ellipk(m))
    return math.where(m <= 1.0, value, math.nan)
