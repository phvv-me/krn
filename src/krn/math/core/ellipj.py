from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def ellipj[F: fp](u: F, m: F) -> tuple[F, F, F, F]:
    """The Jacobi elliptic functions (sn, cn, dn, ph) of u with parameter m, for 0 <= m <= 1: ph is the amplitude, sn is
    sin(ph), cn is cos(ph), and dn is sqrt(1 - m sn**2). Landen's descent of the arithmetic-geometric mean, six levels,
    which degenerates at m = 1, where the functions are tanh(u), sech(u), sech(u) and the amplitude atan(sinh(u))."""
    a0 = m * 0.0 + 1.0
    b0 = math.sqrt(1.0 - m)
    a1 = 0.5 * (a0 + b0)
    b1 = math.sqrt(a0 * b0)
    c1 = 0.5 * (a0 - b0)
    a2 = 0.5 * (a1 + b1)
    b2 = math.sqrt(a1 * b1)
    c2 = 0.5 * (a1 - b1)
    a3 = 0.5 * (a2 + b2)
    b3 = math.sqrt(a2 * b2)
    c3 = 0.5 * (a2 - b2)
    a4 = 0.5 * (a3 + b3)
    b4 = math.sqrt(a3 * b3)
    c4 = 0.5 * (a3 - b3)
    a5 = 0.5 * (a4 + b4)
    b5 = math.sqrt(a4 * b4)
    c5 = 0.5 * (a4 - b4)
    a6 = 0.5 * (a5 + b5)
    c6 = 0.5 * (a5 - b5)
    phi6 = 64.0 * a6 * u
    phi5 = 0.5 * (phi6 + math.asin(c6 / a6 * math.sin(phi6)))
    phi4 = 0.5 * (phi5 + math.asin(c5 / a5 * math.sin(phi5)))
    phi3 = 0.5 * (phi4 + math.asin(c4 / a4 * math.sin(phi4)))
    phi2 = 0.5 * (phi3 + math.asin(c3 / a3 * math.sin(phi3)))
    phi1 = 0.5 * (phi2 + math.asin(c2 / a2 * math.sin(phi2)))
    phi0 = 0.5 * (phi1 + math.asin(c1 / a1 * math.sin(phi1)))
    at_one = m == 1.0
    sine = math.where(at_one, math.tanh(u), math.sin(phi0))
    cosine = math.where(at_one, 1.0 / math.cosh(u), math.cos(phi0))
    delta = math.where(at_one, 1.0 / math.cosh(u), math.sqrt(1.0 - m * sine * sine))
    amplitude = math.where(at_one, math.atan(math.sinh(u)), phi0)
    return sine, cosine, delta, amplitude
