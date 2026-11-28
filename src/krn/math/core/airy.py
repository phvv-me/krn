from ._airy_unscaled import _airy_unscaled
from ._base import fp, operation


@operation
def airy[F: fp](x: F) -> tuple[F, F, F, F]:
    """The Airy functions and their derivatives as the tuple (Ai(x), Ai'(x), Bi(x), Bi'(x)) (scipy airy), by the regions
    of the module docstring."""
    return _airy_unscaled(x)
