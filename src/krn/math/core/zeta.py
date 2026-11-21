from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._zeta_shifted import _zeta_shifted


@Binary
@operation
def zeta[F: fp](s: F, q: F) -> F:
    """The Hurwitz zeta function sum over k >= 0 of (q + k) ** -s, for s >= 1 and q >= 0. It is infinity at s = 1 and at
    q = 0 for s > 1, as scipy's; any other argument gives NaN. Euler-Maclaurin with nine terms and six Bernoulli
    corrections."""
    value = math.where((s == 1.0) or (q == 0.0), s * 0.0 + math.inf, _zeta_shifted(s, q))
    # at s = 1 the sum is infinite for every q, so a NaN q changes nothing there, as SciPy has it
    return math.where((s >= 1.0) and ((q >= 0.0) or ((s == 1.0) and (q != q))), value, math.nan)
