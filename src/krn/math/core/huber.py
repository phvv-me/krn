from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def huber[F: fp](delta: F, r: F) -> F:
    """Huber's loss: r * r / 2 for |r| at most delta, delta * (|r| - delta / 2) beyond; infinity for a negative delta
    (scipy huber).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 1 ulp.
    """
    return math.where(
        delta < 0.0,
        math.inf,
        math.where(math.abs(r) <= delta, 0.5 * r * r, delta * (math.abs(r) - 0.5 * delta)),
    )
