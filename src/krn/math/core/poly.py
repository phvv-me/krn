from collections.abc import Sequence

from ._base import fp, intercepted_by_capture, operation


@operation
def poly[F: fp](x: F, c: Sequence[float]) -> F:
    """The polynomial c[0] + c[1] x + ... + c[n] x**n, as numpy.polynomial.polynomial.polyval."""
    intercepted_by_capture("krn.math.poly")
