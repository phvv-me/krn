from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import f64
from ...types.numbers.integer import i64


@kernel
def _sin_cos_f64_lanes[D: f64](x: D) -> tuple[f64, f64]:
    """The sine and the cosine in f64 with no call and no branch, from one reduction, up to a size of 1e6.

    x is n pi/2 + r with n whole and r within pi/4: pi/2 is taken off in 3 parts, the first 2 of 33 bits, so their
    products with n are exact. What the last 2 differences round away is kept (`lost`) and joins each result before
    its one last rounding, with the cubic term of the sine and inside the bracket of the cosine, which is fdlibm's
    form, 1 or 3/4 less a small difference. The polynomials are fdlibm's, through r**13 and r**14. The sine of a zero
    is that zero, and an infinity or a NaN gives NaNs.
    The sine, measured over 16,384 values of each range on an M4 Pro: 0.61 places up to 0.7, 0.86 up to 8, 0.84 up
    to 1000, 0.89 up to 1e6, and 0.50 at the 3,180 values beside the first 636 multiples of pi/2; libm is within
    0.80. Without `lost` and with the cosine as 1 + z (...) it was 1.18, 1.35 and 1.86."""
    n = math.rint(x * 0.6366197723675814)
    first = math.fma(n, -1.5707963267341256, x)
    coarse = math.fma(n, -6.077100506303966e-11, first)
    r = math.fma(n, -2.0222662487959506e-21, coarse)
    lost = math.fma(n, -6.077100506303966e-11, first - coarse) + math.fma(n, -2.0222662487959506e-21, coarse - r)
    sine, cosine = _of_remainder(r, lost)
    return _by_quarter(x, n, sine, cosine)


@kernel
def _sin_cos_f64_quick(x: f64) -> tuple[f64, f64]:
    """The pair without what the reduction loses, for a size up to 1000: the sine within 1.2 places.

    For a caller whose own product or quotient costs more places than `lost` saves, as a complex function does: the
    sine of a `c128` is within 2.3 places with either pair, and takes 0.3 ns a value less with this one."""
    n = math.rint(x * 0.6366197723675814)
    coarse = math.fma(n, -6.077100506303966e-11, math.fma(n, -1.5707963267341256, x))
    sine, cosine = _of_remainder(math.fma(n, -2.0222662487959506e-21, coarse), f64(0.0))
    return _by_quarter(x, n, sine, cosine)


@kernel
def _by_quarter[D: f64](x: D, n: D, sine: D, cosine: D) -> tuple[f64, f64]:
    """The sine and the cosine of x from those of its remainder after n quarter turns: n, read from the bits of
    n + 1.5 * 2**52, picks which is which, and their signs. The sine of a zero is that zero."""
    whole = (math.bitcast(n + 6755399441055744.0, i64) & 0xFFFFFFFFFFFFF) - 2251799813685248
    along = math.where((whole & 1) != 0, cosine, sine)
    across = math.where((whole & 1) != 0, sine, cosine)
    turned = math.where((whole & 2) != 0, -along, along)
    return math.where(x == 0.0, x, turned), math.where(((whole + 1) & 2) != 0, -across, across)


@kernel
def _of_remainder[D: f64](r: D, lost: D) -> tuple[f64, f64]:
    """The sine and the cosine of r + lost for r within pi/4 and a `lost` below its last place, each rounded once."""
    z = r * r
    high = math.fma(z, 1.58969099521155010221e-10, -2.50507602534068634195e-08, z, 2.75573137070700676789e-06)
    odd = math.fma(high, z, -1.98412698298579493134e-04, z, 8.33333333332248946124e-03)
    cube = math.fma(odd, z, -1.66666666666666324348e-01)
    top = math.fma(z, -1.13596475577881948265e-11, 2.08757232129817482790e-09, z, -2.75573143513906633035e-07)
    even = math.fma(top, z, 2.48015872894767294178e-05, z, -1.38888888888741095749e-03)
    even = math.fma(even, z, 4.16666666666666019037e-02)
    quarter = math.where(z < 0.09, f64(0.0), f64(0.25))
    sine = r + math.fma(r * z, cube, lost * math.fma(f64(-0.5), z, 1.0))
    cosine = (1.0 - quarter) - math.fma(lost, r, math.fma(f64(0.5), z, -quarter) - z * (z * even))
    return sine, cosine
