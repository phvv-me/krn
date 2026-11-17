"""The real zeros of the Airy and Bessel functions of scipy.special, as host functions that return device tensors.
Each zero is found from a start by a few steps on the function itself: Newton on the Airy functions (airy), and secant
steps on the Bessel functions of this package (jv, yv). The start is McMahon's asymptotic expansion, or Olver's for the
first zeros of large order, where McMahon's is not asymptotic. Each family is a kernel with one item per zero; the item
index is read from a carrier array of length nt, so the returned arrays take their shape from it.

The complex-valued zero functions of scipy.special (erf_zeros, fresnel_zeros, fresnelc_zeros, fresnels_zeros) are not
real and are outside krn's real surface."""

import numpy as np

from krn import math
from krn._internals.operation import operation
from krn.frontend.iteration import items
from krn.frontend.kernel import kernel
from krn.frontend.memory import Vector, empty_like
from krn.frontend.tensor import Tensor
from krn.math.airy import airy
from krn.math.bessel_jy import jv, yv
from krn.math.roots import launch_rule
from krn.runtime.api import default_device
from krn.types.numbers.floating import fp


@operation
def _airy_guess[F: fp](k: F, kind: F) -> F:
    """McMahon's start for the k-th zero of Ai (kind 0), Ai' (kind 1), Bi (kind 2) or Bi' (kind 3). With
    t = 3 pi (4k - s) / 8, where s = 1 for the zeros of Ai and Bi' and s = 3 for those of Ai' and Bi, the zero is
    -t**(2/3) (1 + c1 / t**2 + c2 / t**4), with (c1, c2) = (5/48, -5/36) for the functions and (-7/48, 35/288) for
    their derivatives."""
    derivative = math.floor(kind * 0.5) * 2.0 != kind
    shift = math.where((kind == 1.0) or (kind == 2.0), k * 0.0 + 3.0, k * 0.0 + 1.0)
    t = 3.141592653589793 * 0.375 * (4.0 * k - shift)
    c1 = math.where(derivative, k * 0.0 - 7.0 / 48.0, k * 0.0 + 5.0 / 48.0)
    c2 = math.where(derivative, k * 0.0 + 35.0 / 288.0, k * 0.0 - 5.0 / 36.0)
    return -math.exp((2.0 / 3.0) * math.log(t)) * (1.0 + c1 / (t * t) + c2 / (t * t * t * t))


@operation
def _airy_zero[F: fp](k: F, kind: F) -> F:
    """The k-th zero of Ai (kind 0), Ai' (kind 1), Bi (kind 2) or Bi' (kind 3): McMahon's start, then twelve Newton
    steps. The value is Ai, Ai', Bi or Bi' and the slope is Ai', x Ai, Bi' or x Bi, since the derivatives of Ai' and Bi'
    are x Ai and x Bi."""
    x = _airy_guess(k, kind)
    for _ in range(12):
        ai, aip, bi, bip = airy(x)
        value = math.where(kind < 0.5, ai, math.where(kind < 1.5, aip, math.where(kind < 2.5, bi, bip)))
        slope = math.where(kind < 0.5, aip, math.where(kind < 1.5, x * ai, math.where(kind < 2.5, bip, x * bi)))
        x = x - value / slope
    return x


@operation
def _airy_zero_row[F: fp](k: F, first: F) -> tuple[F, F, F, F]:
    """One row of scipy's ai_zeros (first = 0) or bi_zeros (first = 2): the k-th zero z of the function, the k-th
    zero zp of its derivative, the function at zp, and the derivative at z."""
    z = _airy_zero(k, first)
    zp = _airy_zero(k, first + 1.0)
    ai_zp, _, bi_zp, _ = airy(zp)
    _, aip_z, _, bip_z = airy(z)
    is_ai = first < 0.5
    return z, zp, math.where(is_ai, ai_zp, bi_zp), math.where(is_ai, aip_z, bip_z)


@kernel
def _airy_zeros_nodes[F: fp](index: Vector[F], first: F):
    z_out = empty_like(index)
    zp_out = empty_like(index)
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index.shape[0]):
        z, zp, value, slope = _airy_zero_row(index[i] + 1.0, first)
        z_out[i] = z
        zp_out[i] = zp
        value_out[i] = value
        slope_out[i] = slope
    return z_out, zp_out, value_out, slope_out


@operation
def _olver_start[F: fp](k: F, order: F, family: F) -> F:
    """Olver's start for the k-th zero of the family (DLMF 10.21.25, 10.21.32 and 10.21.33): with alpha = 2^(-1/3) (-a),
    where a is the k-th Airy zero (Ai for J, Ai' for J', Bi for Y, Bi' for Y'), it is order + alpha order^(1/3) +
    c alpha^2 order^(-1/3), with c = 3/10 for the zeros (DLMF alpha_2 = 3/10 alpha^2) and c = 7/80 for the
    derivatives. The derivative constant is empirical: checked against scipy over orders 0 to 60 and k 1 to 40, not
    taken from DLMF."""
    nu = math.where(order < 0.5, order * 0.0 + 1.0, order)
    derivative = (family > 0.5) and (family < 2.5)
    odd = family - math.floor(family * 0.5) * 2.0
    kind = math.where(derivative, k * 0.0 + 1.0, k * 0.0) + math.where(odd > 0.5, k * 0.0, k * 0.0 + 2.0)
    alpha = -0.7937005259840998 * _airy_zero(k, kind)
    c = math.where(derivative, k * 0.0 + 0.0875, k * 0.0 + 0.3)
    cube = math.exp(math.log(nu) / 3.0)
    return nu + alpha * cube + c * alpha * alpha / cube


@operation
def _bessel_guess[F: fp](k: F, order: F, family: F) -> F:
    """The start for the k-th positive zero of the family: Y_order (0), J_order' (1), Y_order' (2) or J_order (3).
    McMahon's (DLMF 10.21.19 and 10.21.20): with mu = 4 order**2 and beta = (k + order / 2 - phase) pi, the zero is
    beta - c1 / (8 beta) - c2 / (8 beta)**3, with phase 3/4 for Y_order and J_order' and 1/4 for Y_order' and J_order,
    (c1, c2) = (mu - 1, 4 (mu - 1) (7 mu - 31) / 3) for the zeros of J and Y, and (mu + 3, 4 (7 mu**2 + 82 mu - 9) / 3)
    for the zeros of J' and Y'. Olver's (_olver_start) replaces it where k < order / 4 (zeros) or k < order / 10
    (derivatives), where McMahon's start is a unit or more off."""
    mu = 4.0 * order * order
    phase = math.where(family < 1.5, k * 0.0 + 0.75, k * 0.0 + 0.25)
    beta = (k + 0.5 * order - phase) * 3.141592653589793
    eighth = 8.0 * beta
    derivative = (family > 0.5) and (family < 2.5)
    first = math.where(derivative, mu + 3.0, mu - 1.0)
    second = math.where(
        derivative,
        4.0 * (7.0 * mu * mu + 82.0 * mu - 9.0) / 3.0,
        4.0 * (mu - 1.0) * (7.0 * mu - 31.0) / 3.0,
    )
    mcmahon = beta - first / eighth - second / (eighth * eighth * eighth)
    ratio = math.where(derivative, k * 0.0 + 0.1, k * 0.0 + 0.25)
    olver = (order > 0.5) and (k < ratio * order)
    return math.where(olver, _olver_start(k, order, family), mcmahon)


@operation
def _bessel_value[F: fp](x: F, order: F, family: F) -> F:
    """The function of the family at x: Y_order (0), J_order' (1), Y_order' (2) or J_order (3). The derivatives use
    f' = (order / x) f - f_(order + 1), for f = J or Y."""
    jn = jv(order, x)
    jn_next = jv(order + 1.0, x)
    yn = yv(order, x)
    yn_next = yv(order + 1.0, x)
    return math.where(
        family < 0.5,
        yn,
        math.where(family < 1.5, (order / x) * jn - jn_next, math.where(family < 2.5, (order / x) * yn - yn_next, jn)),
    )


@operation
def _bessel_zero[F: fp](k: F, order: F, family: F, tol: F) -> F:
    """The k-th positive zero of the family, by forty secant steps on _bessel_value from the start. The secant method
    needs no derivative, and the family J_order never selects jv(order + 1), the value that the Bessel module returns
    as NaN at the zeros of J_order (reported to math-a). A step is limited to one unit, below the spacing of about pi
    between zeros, and frozen once the iterates agree to tol relative (the square root of the machine epsilon): closer
    than that the values differ by rounding alone, and a secant step on them leaps to a neighbouring zero (measured: the
    39th zero of J_2 went to 125.86 instead of 124.86 in float64)."""
    previous = _bessel_guess(k, order, family)
    current = previous * 1.0001
    value_previous = _bessel_value(previous, order, family)
    value = _bessel_value(current, order, family)
    for _ in range(40):
        step = math.where(value == value_previous, value * 0.0, value * (current - previous) / (value - value_previous))
        step = math.where(step > 1.0, value * 0.0 + 1.0, math.where(step < -1.0, value * 0.0 - 1.0, step))
        settled = (current - previous) * (current - previous) <= tol * tol * current * current
        step = math.where(settled, value * 0.0, step)
        following = current - step
        previous = current
        value_previous = value
        current = following
        value = _bessel_value(current, order, family)
    return current


@kernel
def _bessel_zeros_nodes[F: fp](index: Vector[F], order: F, family: F, tol: F):
    z_out = empty_like(index)
    for i in items(index.shape[0]):
        z_out[i] = _bessel_zero(index[i] + 1.0, order, family, tol)
    return z_out


@kernel
def _bessel_zeros_pair_nodes[F: fp](index: Vector[F], order: F, family: F, pair_order: F, pair_family: F, tol: F):
    z_out = empty_like(index)
    v_out = empty_like(index)
    for i in items(index.shape[0]):
        z = _bessel_zero(index[i] + 1.0, order, family, tol)
        z_out[i] = z
        v_out[i] = _bessel_value(z, pair_order, pair_family)
    return z_out, v_out


@operation
def _jnjnp_zero[F: fp](c: F, width: F, tol: F) -> F:
    """The zero of candidate c = pair * width + (k - 1), with pair = 2 order + kind: the k-th zero of J_order (kind 0)
    or of J_order' (kind 1). J_0' has the zeros of J_1, so its pair takes the J_1 family."""
    pair = math.floor(c / width)
    order = math.floor(pair * 0.5)
    derivative = pair - 2.0 * order
    k = c - pair * width + 1.0
    order_zero = order < 0.5
    eff_order = order + derivative * math.where(order_zero, order * 0.0 + 1.0, order * 0.0)
    family = math.where(derivative < 0.5, k * 0.0 + 3.0, math.where(order_zero, k * 0.0 + 3.0, k * 0.0 + 1.0))
    return _bessel_zero(k, eff_order, family, tol)


@kernel
def _jnjnp_nodes[F: fp](index: Vector[F], width: F, tol: F):
    z_out = empty_like(index)
    for i in items(index.shape[0]):
        z_out[i] = _jnjnp_zero(index[i], width, tol)
    return z_out


def ai_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The first nt zeros of Ai and of Ai', and the values Ai at the zeros of Ai' and Ai' at the zeros of Ai, in
    scipy's order: (a, a', Ai(a'), Ai'(a)), with a the zeros of Ai, a' those of Ai', and k = 1 the zero nearest the
    origin. Newton from McMahon's start."""
    return launch_rule(_airy_zeros_nodes, nt, dtype, device, 0.0)


def bi_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The first nt zeros of Bi and of Bi', and the values Bi at the zeros of Bi' and Bi' at the zeros of Bi, in
    scipy's order: (b, b', Bi(b'), Bi'(b))."""
    return launch_rule(_airy_zeros_nodes, nt, dtype, device, 2.0)


def _checked_order(name: str, n: int) -> None:
    if n < 0:
        raise ValueError(f"{name} needs an order n >= 0, got n = {n}")


def _settle_tolerance(dtype: type) -> float:
    """The relative width below which a secant step freezes: about a hundred machine epsilons of the dtype, far above
    the rounding of the values and close enough that the frozen zero is within the secant's own error."""
    return 100.0 * float(np.finfo(np.dtype(dtype).name).eps)


def _family_zeros(order: int, family: int, nt: int, dtype: type, device) -> Tensor:
    return launch_rule(_bessel_zeros_nodes, nt, dtype, device, float(order), float(family), _settle_tolerance(dtype))


def jn_zeros(n: int, nt: int, dtype: type = np.float64, device=None) -> Tensor:
    """The first nt positive zeros of the Bessel function of the first kind J_n, as scipy.special.jn_zeros(n, nt):
    ascending, from McMahon's or Olver's start and secant steps on J_n. Requires an integer order n >= 0."""
    _checked_order("jn_zeros", n)
    return _family_zeros(n, 3, nt, dtype, device)


def yn_zeros(n: int, nt: int, dtype: type = np.float64, device=None) -> Tensor:
    """The first nt positive zeros of the Bessel function of the second kind Y_n, as scipy.special.yn_zeros(n, nt)."""
    _checked_order("yn_zeros", n)
    return _family_zeros(n, 0, nt, dtype, device)


def jnp_zeros(n: int, nt: int, dtype: type = np.float64, device=None) -> Tensor:
    """The first nt positive zeros of J_n', as scipy.special.jnp_zeros(n, nt). For n = 0, J_0' = -J_1, so the zeros are
    those of J_1 (the zero at the origin is not counted)."""
    _checked_order("jnp_zeros", n)
    if n == 0:
        return jn_zeros(1, nt, dtype, device)
    return _family_zeros(n, 1, nt, dtype, device)


def ynp_zeros(n: int, nt: int, dtype: type = np.float64, device=None) -> Tensor:
    """The first nt positive zeros of Y_n', as scipy.special.ynp_zeros(n, nt). For n = 0, Y_0' = -Y_1."""
    _checked_order("ynp_zeros", n)
    if n == 0:
        return yn_zeros(1, nt, dtype, device)
    return _family_zeros(n, 2, nt, dtype, device)


def jnyn_zeros(n: int, nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The zeros of J_n, J_n', Y_n and Y_n', in scipy's order: (jn_zeros, jnp_zeros, yn_zeros, ynp_zeros)."""
    return (
        jn_zeros(n, nt, dtype, device),
        jnp_zeros(n, nt, dtype, device),
        yn_zeros(n, nt, dtype, device),
        ynp_zeros(n, nt, dtype, device),
    )


def y0_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The first nt zeros of Y_0 and the values Y_1 at them, as scipy.special.y0_zeros(nt) (real zeros: its complex
    form is not offered)."""
    return launch_rule(_bessel_zeros_pair_nodes, nt, dtype, device, 0.0, 0.0, 1.0, 0.0, _settle_tolerance(dtype))


def y1_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The first nt zeros of Y_1 and the values Y_0 at them, as scipy.special.y1_zeros(nt)."""
    return launch_rule(_bessel_zeros_pair_nodes, nt, dtype, device, 1.0, 0.0, 0.0, 0.0, _settle_tolerance(dtype))


def y1p_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The first nt zeros of Y_1' and the values Y_1 at them, as scipy.special.y1p_zeros(nt)."""
    return launch_rule(_bessel_zeros_pair_nodes, nt, dtype, device, 1.0, 2.0, 1.0, 0.0, _settle_tolerance(dtype))


def jnjnp_zeros(nt: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The first nt zeros of J_n (t = 0) and of J_n' (t = 1) for every order n, ascending, with the order n and the
    serial number m (from 1; the origin is m = 0), as scipy.special.jnjnp_zeros(nt). The candidates come from the
    device; the merge orders them on the host. J_0' repeats the zeros of J_1, and a tie puts the J_n zero first."""
    count = 2 * (nt + 1) * nt
    found = launch_rule(_jnjnp_nodes, count, dtype, device, float(nt), _settle_tolerance(dtype)).numpy()
    pair = np.arange(count) // nt
    values = np.concatenate(([0.0], found)).astype(dtype)
    order = np.concatenate(([0], pair // 2))
    kind = np.concatenate(([1], pair % 2))
    serial = np.concatenate(([0], np.arange(count) % nt + 1))
    chosen = np.lexsort((kind, values))[:nt]
    target = default_device() if device is None else device
    return (
        target._upload(values[chosen]),
        target._upload(order[chosen].astype(np.int32)),
        target._upload(serial[chosen].astype(np.int32)),
        target._upload(kind[chosen].astype(np.int32)),
    )
