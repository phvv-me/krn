from ..._internals.forms import Classified
from ..._internals.operation import declaration, missing, selects_by
from ...types.classes import Class
from ...types.numbers.integer import u1
from ...types.numbers.scalar import Scalar
from .. import classified
from ._base import intercepted_by_capture


@Classified
@selects_by("classes", Class, classified.is_, lambda classes: {"word": Class(classes).value})
@missing(instead="pass the classes as a constant of krn.types, as in is_(x, T.nan)")
@declaration
def is_[S: Scalar](x: S) -> u1:
    """Whether `x` is in one of the IEEE 754 classes `classes` names: `is_(x, T.nan | T.inf)`."""
    intercepted_by_capture("math.is_")
