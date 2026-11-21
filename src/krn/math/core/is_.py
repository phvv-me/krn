from ..._internals.forms import Classified
from ..._internals.operation import declaration, missing, selects_by
from ...frontend.declarations import intercepted_by_capture
from ...types.classes import Class
from ...types.numbers.integer import u1
from ...types.numbers.scalar import Scalar
from .. import classified


@Classified
@selects_by("classes", Class, classified.is_, lambda classes: {"word": Class(classes).value})
@missing(instead="pass the classes as a constant of krn.types, as in is_(x, T.nan)")
@declaration
def is_[S: Scalar](x: S) -> u1:
    """Whether `x` is in one of the IEEE 754 classes `classes` names: `is_(x, T.nan | T.inf)`.

    `classes` is a constant of `krn.types`: `T.nan`, `T.inf` (plus infinity; `-T.inf` is minus infinity), `T.normal`,
    `T.subnormal`, `T.zero`, their unions `T.finite`, `T.negative` and `T.positive`, and any of them joined with `|`,
    met with `&`, complemented with `~` or mirrored to the other sign with `-`.
    The test reads the bits of the value: one unsigned comparison or 2 for each run of neighboring classes, exact on a
    device whose arithmetic reads a subnormal as zero. An integer is zero or normal. Elementwise on tiles."""
    intercepted_by_capture("math.is_")
