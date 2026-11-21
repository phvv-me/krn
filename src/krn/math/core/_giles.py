from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _giles[F: fp](w: F, z: F) -> F:
    """z times Giles's polynomial of w = -log((1 - y)(1 + y)) for the inverse error function of y, with z = y: the
    central polynomial in w - 2.5 below w = 5, and the tail polynomial in sqrt(w) - 3 above it."""
    shifted = w - 2.5
    root = math.sqrt(w) - 3.0
    central = math.polyval(
        shifted,
        (
            1.50140941,
            0.246640727,
            -0.00417768164,
            -0.00125372503,
            0.00021858087,
            -4.39150654e-06,
            -3.5233877e-06,
            3.43273939e-07,
            2.81022636e-08,
        ),
    )
    tail = math.polyval(
        root,
        (
            2.83297682,
            1.00167406,
            0.00943887047,
            -0.0076224613,
            0.00573950773,
            -0.00367342844,
            0.00134934322,
            0.000100950558,
            -0.000200214257,
        ),
    )
    return math.where(w < 5.0, central, tail) * z
