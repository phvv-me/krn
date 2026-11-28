import numpy as np

from ._base import Tensor, Vector, empty_like, fp, items, kernel, math, operation


@operation
def _log_gamma_modulus[F: fp](shift: F, y: F) -> F:
    """ln|Gamma(shift + i y)| for shift > 0: ln Gamma(shift) - (1/2) sum_k ln(1 + y^2/(shift + k)^2), with 400 terms
    and the tail sum_(k >= 400) ln(1 + y^2/(shift + k)^2) from its integral approximation to second order."""
    total = shift * 0.0
    for k in range(400):
        t = shift + (shift * 0.0 + k)
        total = total + math.log(1.0 + y * y / (t * t))
    t_tail = shift + 399.5
    tail = y * y / t_tail - y * y * y * y / (2.0 * t_tail * t_tail * t_tail)
    return math.gammaln(shift) - 0.5 * (total + tail)


@operation
def _initial_values[F: fp](a: F) -> tuple[F, F]:
    """W(a, 0) and W'(a, 0) from the moduli of the Gamma ratio, with y = a / 2."""
    y = 0.5 * a
    difference = _log_gamma_modulus(a * 0.0 + 0.25, y) - _log_gamma_modulus(a * 0.0 + 0.75, y)
    ratio = math.exp(0.5 * difference)
    w0 = 0.5946035575013605 * ratio
    wp0 = -0.8408964152537145 / ratio
    return w0, wp0


@operation
def _even_series[F: fp](a: F, x: F) -> tuple[F, F]:
    """The even real Maclaurin solution y_e(x) and its derivative."""
    x2 = x * x
    x4 = x2 * x2
    s_prev = x * 0.0
    s = x * 0.0 + 1.0
    value = s
    slope_sum = x * 0.0
    for m in range(60):
        mf = (x * 0.0 + m) * 2.0
        s_next = (a * x2 * s - 0.25 * x4 * s_prev) / ((mf + 2.0) * (mf + 1.0))
        value = value + s_next
        slope_sum = slope_sum + (mf + 2.0) * s_next
        s_prev = s
        s = s_next
    x_safe = x * 0.0 + 1.0 if x == 0.0 else x
    slope = x * 0.0 if x == 0.0 else slope_sum / x_safe
    return value, slope


@operation
def _odd_series[F: fp](a: F, x: F) -> tuple[F, F]:
    """The odd real Maclaurin solution y_o(x) and its derivative, from r_m = c_(2m+1) x^(2m), generated directly by
    r_(m+1) = (a x^2 r_m - x^4 r_(m-1) / 4) / ((2m+3)(2m+2)), with y_o = x sum r_m and y_o' = sum (2m+1) r_m."""
    x2 = x * x
    x4 = x2 * x2
    r_prev = x * 0.0
    r = x * 0.0 + 1.0
    value = r
    slope = r
    for m in range(60):
        mf = (x * 0.0 + m) * 2.0
        r_next = (a * x2 * r - 0.25 * x4 * r_prev) / ((mf + 3.0) * (mf + 2.0))
        value = value + r_next
        slope = slope + (mf + 3.0) * r_next
        r_prev = r
        r = r_next
    return x * value, slope


@operation
def _weber_at[F: fp](a: F, x: F) -> tuple[F, F]:
    """W(a, x) and W'(a, x) as the combination of the even and odd series with the initial values."""
    w0, wp0 = _initial_values(a)
    even, even_slope = _even_series(a, x)
    odd, odd_slope = _odd_series(a, x)
    return w0 * even + wp0 * odd, w0 * even_slope + wp0 * odd_slope


@kernel
def _pbwa_nodes[F: fp](index: Vector[F], a: F, x_max: F):
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index.shape[0]):
        x = index[i]
        value, slope = _weber_at(a, x)
        outside = x * 0.0 / (x * 0.0)
        invalid = math.abs(x) > x_max
        value_out[i] = outside if invalid else value
        slope_out[i] = outside if invalid else slope
    return value_out, slope_out


def pbwa(a: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """W(a, x) and W'(a, x) at each x of an array, as scipy.special.pbwa(a, x), for real a."""
    values = np.asarray(x, dtype=dtype)
    order = dtype(a)
    x_max = dtype(6.0) if -4.0 <= a <= 2.0 else dtype(-1.0)
    if device is None:
        return _pbwa_nodes(values, order, x_max)
    return _pbwa_nodes[device](values, order, x_max)
