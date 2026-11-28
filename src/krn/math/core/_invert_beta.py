from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .betainc import betainc
from .betaincc import betaincc
from .betaln import betaln


@operation
def _invert_beta[F: fp](a: F, b: F, y: F, lower: F) -> F:
    """The x with I_x(a, b) = y when `lower` is 1, or betaincc(a, b, x) = y when it is 0, solved on the tail of the
    smaller of y and 1 - y as _gamma_invert. Bisection on log(x) over the whole float range, from e**-745 to 1, with a
    fixed count of halvings; then two Newton steps in x, with the density x**(a - 1) (1 - x)**(b - 1) / beta(a, b) as
    the derivative of I, clipped to [0, 1] since a root within float32 rounding of 1 can step past it."""
    small = y < 0.5
    target = y if small else 1.0 - y
    tail = lower if small else 1.0 - lower
    low = target * 0.0 - 745.0
    high = target * 0.0
    for _ in range(64):
        middle = (low + high) * 0.5
        x = math.exp(middle)
        mass = betainc(a, b, x) if tail > 0.5 else betaincc(a, b, x)
        below = mass < target if tail > 0.5 else mass > target
        low = middle if below else low
        high = high if below else middle
    x = math.exp((low + high) * 0.5)
    for _ in range(2):
        mass = betainc(a, b, x) if tail > 0.5 else betaincc(a, b, x)
        density = math.exp((a - 1.0) * math.log(x) + (b - 1.0) * math.log1p(-x) - betaln(a, b))
        stepped = x - (2.0 * tail - 1.0) * (mass - target) / density
        x = math.clip(stepped, 0.0, 1.0) if x > 0.0 else x
    return x
