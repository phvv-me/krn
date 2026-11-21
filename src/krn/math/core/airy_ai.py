from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._airy_unscaled import _airy_unscaled


@operation
def airy_ai[F: fp](x: F) -> F:
    """The Airy function Ai(x) (torch airy_ai), the first component of `airy`.

    Approximate, with the bounds of `airy` for Ai.
    """
    ai, _, _, _ = _airy_unscaled(x)
    return ai
