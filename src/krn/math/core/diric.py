from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _two_sum[F: fp](a: F, b: F) -> tuple[F, F]:
    """a + b as a pair (s, e): s the rounded sum and e its exact rounding error."""
    s = a + b
    shift = s - a
    return s, (a - (s - shift)) + (b - shift)


@operation
def _two_prod[F: fp](a: F, b: F | float) -> tuple[F, F]:
    """a * b as a pair (p, e): p the rounded product and e its exact rounding error, by a fused multiply-add."""
    p = a * b
    return p, math.fma(a, b, -p)


@operation
def _minus_turns[F: fp](hi: F, lo: F, turns: F) -> tuple[F, F]:
    """hi + lo - turns 2 pi as a pair, for an integer turns: 2 pi is three float32 words, the products of turns with the
    first two are exact pairs, and every sum keeps its rounding error, so the large terms cancel exactly and the pair
    keeps the rest to about 1e-14 for turns up to 2**22."""
    p1, e1 = _two_prod(turns, 6.2831854820251465)
    p2, e2 = _two_prod(turns, -1.7484555314695172e-07)
    p3 = turns * -6.8604980400235275e-15
    total, err = _two_sum(hi, -p1)
    lo = lo + err
    total, err = _two_sum(total, -e1)
    lo = lo + err
    total, err = _two_sum(total, -p2)
    lo = lo + err
    total, err = _two_sum(total, -e2)
    lo = lo + err
    total, err = _two_sum(total, -p3)
    return _two_sum(total, lo + err)


@Binary
@operation
def diric[F: fp](x: F, n: F) -> F:
    """The Dirichlet kernel sin(n x / 2) / (n sin(x / 2)) of scipy.special.diric, for an integer n >= 1. The argument is
    reduced to x = 2 pi k + r as a pair, and n r / 2 to a pair reduced again, so the phase of the numerator keeps its
    digits at large whole x and n; the zeros of sin(x / 2) are exact: there the value is the limit (-1)**((n - 1) k).
    A non-integer or non-positive n gives NaN.

    Approximate, measured on apple_m4 and neon over the test grid of float32 values: absolute error 2.5e-7 and 1.3e-7
    (the function is at most one in magnitude); at the whole operands of the integer cell, up to 2**24, the error is 2.1
    and 1.1 ulp of scipy's value. In float64 on neon it is 2.2e-16 from a 60-digit reference, while scipy's own float64
    values differ from that reference by 3.5e-14 on the same grid, so the test bound is 1e-12 against scipy.
    """
    turns = math.rint(x / 6.283185307179586)
    rh, rl = _minus_turns(x, x * 0.0, turns)
    half_n = n * 0.5
    ph, pe = _two_prod(half_n, rh)
    cycles = math.rint(ph / 6.283185307179586)
    sh, sl = _minus_turns(ph, pe + half_n * rl, cycles)
    numerator = math.sin(sh) + sl * math.cos(sh)
    half_r = rh * 0.5
    denominator = math.sin(half_r) + rl * 0.5 * math.cos(half_r)
    ratio = math.where(rh == 0.0, rh * 0.0 + 1.0, numerator / (n * denominator))
    n_even = n - 2.0 * math.floor(half_n) == 0.0
    turns_odd = turns - 2.0 * math.floor(turns * 0.5) == 1.0
    value = math.where(n_even and turns_odd, -ratio, ratio)
    return math.where((n >= 1.0) and (n == math.floor(n)), value, math.nan)
