"""The Airy functions Ai and Bi of `krn.math` and their derivatives, as scipy.special (airy, airye) and torch.special
(airy_ai). For x above 9.5 they are the Abramowitz and Stegun 10.4.59 to 10.4.62 asymptotic forms in zeta = 2/3 x**1.5,
with the terms built by recurrence; for 0.5 below x at most 9.5 they are the modified Bessel functions of order 1/3 and
2/3 of zeta (DLMF 9.6.2 and 9.6.6 and their derivatives) through the kv and iv of this package; for -2 at most x at most
0.5 they are the Maclaurin series of f and g (A&S 10.4.2 to 10.4.5); for x below -9.5 they are the A&S 10.4.60 to
10.4.63 forms in zeta. Between -9.5 and -2 they are the Bessel functions of the first kind of order 1/3 and 2/3 of zeta
(`krn.math.jv`), by DLMF 9.6.6."""

from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._airy_unscaled import _airy_unscaled


@operation
def airy[F: fp](x: F) -> tuple[F, F, F, F]:
    """The Airy functions and their derivatives as the tuple (Ai(x), Ai'(x), Bi(x), Bi'(x)) (scipy airy), by the
    regions of the module docstring. At plus infinity the limits 0, 0, inf, inf are returned: scipy 1.18 gives NaN there
    for all four, which is the deviation this function makes on purpose, and at negative infinity the result is NaN.

    Approximate, measured against scipy.special.airy over x from -1e4 to 1e3: absolute error on apple_m4 in float32 of
    1e-7 (Ai, Bi) and 5e-6 (derivatives) below -1000, 1e-7 and 2e-6 from -1000 to -100, 2e-7 and 1e-6 from -100 to
    -9.5, 5e-7 for -2 to 0.5, and relative 1e-5 above 0.5 (the measured worst errors are 1.2e-8, 1.4e-6, 2.9e-8, 6.7e-7,
    3.9e-8, 4.5e-7, 8.6e-8, 3.3e-7, 2.5e-7 and 6.5e-6); on neon in float64, absolute 2e-15 for -2 to 0.5, 1e-12 for -100
    to -9.5, 3e-11 for -1000 to -100 and 1e-9 below -1000, where scipy's own error is the larger part (krn agrees with
    mpmath to 1e-15), and relative 1e-13 above 0.5. The phase of the oscillation is reduced exactly (zeta = 2/3 |x|**1.5
    is carried as a float pair, and 1/(3 pi) and 2 pi are split into float32 constants), so what remains in float32 is
    the rounding of the reduced phase itself: ulp(phase) / 2, about 1.2e-7 radians, times the amplitude of the
    oscillation |x|**(1/4) / sqrt(pi), which is the limit of the format.
    """
    return _airy_unscaled(x)
