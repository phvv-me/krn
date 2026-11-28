from ...types.numbers.integer import i64
from ._base import f64, kernel, math


@kernel
def _sin_cos_f64_lanes[D: f64](x: D) -> tuple[f64, f64]:
    """The sine and the cosine in f64 with no call and no branch, from one reduction, up to a size of 1e6."""
    n = math.rint(x * 0.6366197723675814)
    first = math.fma(n, -1.5707963267341256, x)
    coarse = math.fma(n, -6.077100506303966e-11, first)
    r = math.fma(n, -2.0222662487959506e-21, coarse)
    lost = math.fma(n, -6.077100506303966e-11, first - coarse) + math.fma(n, -2.0222662487959506e-21, coarse - r)
    sine, cosine = _of_remainder(r, lost)
    return _by_quarter(x, n, sine, cosine)


@kernel
def _sin_cos_f64_quick(x: f64) -> tuple[f64, f64]:
    """The pair without what the reduction loses, for a size up to 1000: the sine within 1.2 places."""
    n = math.rint(x * 0.6366197723675814)
    coarse = math.fma(n, -6.077100506303966e-11, math.fma(n, -1.5707963267341256, x))
    sine, cosine = _of_remainder(math.fma(n, -2.0222662487959506e-21, coarse), f64(0.0))
    return _by_quarter(x, n, sine, cosine)


@kernel
def _by_quarter[D: f64](x: D, n: D, sine: D, cosine: D) -> tuple[f64, f64]:
    """The sine and the cosine of x from those of its remainder after n quarter turns: n, read from the bits of
    n + 1.5 * 2**52, picks which is which, and their signs. The sine of a zero is that zero."""
    whole = (math.bitcast(n + 6755399441055744.0, i64) & 0xFFFFFFFFFFFFF) - 2251799813685248
    along = cosine if (whole & 1) != 0 else sine
    across = sine if (whole & 1) != 0 else cosine
    turned = -along if (whole & 2) != 0 else along
    return x if x == 0.0 else turned, -across if ((whole + 1) & 2) != 0 else across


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
    quarter = f64(0.0) if z < 0.09 else f64(0.25)
    sine = r + math.fma(r * z, cube, lost * math.fma(f64(-0.5), z, 1.0))
    cosine = (1.0 - quarter) - math.fma(lost, r, math.fma(f64(0.5), z, -quarter) - z * (z * even))
    return sine, cosine
