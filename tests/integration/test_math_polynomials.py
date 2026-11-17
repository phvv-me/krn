"""The orthogonal polynomials of scipy.special and torch.special on every device `krn.devices()` lists, each against
scipy.special in float64 over a seeded grid of degrees 0 to 15 (the torch kinds V and W against their closed forms,
which scipy does not provide). Float32 runs wherever the target has a route; a target without one refuses the name by
name, which the test asserts. A degree below zero gives zero."""

import numpy as np
from scipy import special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.profile import error_report


def launched(device, kernel_fn, name: str, *arrays: np.ndarray) -> bool:
    """Launch over the first array. True when it ran; False when the target refuses `name` by name, which is checked to
    name the feature and its way out. No numeric result is claimed for a refused name."""
    try:
        kernel_fn[device](*arrays, launch=Items(arrays[0].size))
    except TargetError as error:
        assert name in str(error) and "Instead:" in str(error), str(error)
        return False
    return True


def within(actual: np.ndarray, expected: np.ndarray, label: str, rtol: float, atol: float) -> None:
    """Each finite reference within `rtol` of its size, or `atol` absolutely; NaN exactly where the reference is NaN."""
    report = error_report(actual, expected, rtol=rtol, atol=atol, name=label)
    assert report.passed, report


@kernel
def chebyt_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.chebyt(n[i], x[i])


@kernel
def chebyu_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.chebyu(n[i], x[i])


@kernel
def chebyc_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.chebyc(n[i], x[i])


@kernel
def chebys_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.chebys(n[i], x[i])


@kernel
def sh_chebyt_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.sh_chebyt(n[i], x[i])


@kernel
def sh_chebyu_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.sh_chebyu(n[i], x[i])


@kernel
def sh_legendre_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.sh_legendre(n[i], x[i])


@kernel
def hermite_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.hermite(n[i], x[i])


@kernel
def hermitenorm_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.hermitenorm(n[i], x[i])


@kernel
def laguerre_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.laguerre(n[i], x[i])


@kernel
def legendre_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.legendre(n[i], x[i])


@kernel
def gegenbauer_each(n: Vector[T.i32], alpha: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.gegenbauer(n[i], alpha[i], x[i])


@kernel
def genlaguerre_each(n: Vector[T.i32], alpha: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.genlaguerre(n[i], alpha[i], x[i])


@kernel
def jacobi_each(
    n: Vector[T.i32], alpha: Vector[T.f32], beta: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]
) -> None:
    for i in items(n.shape[0]):
        out[i] = math.jacobi(n[i], alpha[i], beta[i], x[i])


@kernel
def sh_jacobi_each(n: Vector[T.i32], p: Vector[T.f32], q: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.sh_jacobi(n[i], p[i], q[i], x[i])


@kernel
def torch_chebyshev_t_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.chebyshev_polynomial_t(x[i], n[i])


@kernel
def torch_chebyshev_u_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.chebyshev_polynomial_u(x[i], n[i])


@kernel
def torch_chebyshev_v_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.chebyshev_polynomial_v(x[i], n[i])


@kernel
def torch_chebyshev_w_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.chebyshev_polynomial_w(x[i], n[i])


@kernel
def torch_shifted_t_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.shifted_chebyshev_polynomial_t(x[i], n[i])


@kernel
def torch_shifted_u_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.shifted_chebyshev_polynomial_u(x[i], n[i])


@kernel
def torch_shifted_v_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.shifted_chebyshev_polynomial_v(x[i], n[i])


@kernel
def torch_shifted_w_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.shifted_chebyshev_polynomial_w(x[i], n[i])


@kernel
def torch_hermite_h_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.hermite_polynomial_h(x[i], n[i])


@kernel
def torch_hermite_he_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.hermite_polynomial_he(x[i], n[i])


@kernel
def torch_laguerre_l_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.laguerre_polynomial_l(x[i], n[i])


@kernel
def torch_legendre_p_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.legendre_polynomial_p(x[i], n[i])


def _degrees(seed: int, size: int = 800) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 16, size).astype(np.int32)


def _unit(seed: int, size: int = 800) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1.0, 1.0, size).astype(np.float32)


def _span(seed: int, low: float, high: float, size: int = 800) -> np.ndarray:
    return np.random.default_rng(seed).uniform(low, high, size).astype(np.float32)


def test_scipy_two_argument_families_match_scipy_on_every_device() -> None:
    n = _degrees(1)
    x = _unit(2)
    wide = _span(3, -6.0, 6.0)
    positive = _span(4, 0.0, 15.0)
    cases = (
        (chebyt_each, "chebyt", (n, x), sp.eval_chebyt(n, x.astype(np.float64)), 5e-4, 1e-5),
        (chebyu_each, "chebyu", (n, x), sp.eval_chebyu(n, x.astype(np.float64)), 2e-4, 1e-5),
        (chebyc_each, "chebyc", (n, wide), sp.eval_chebyc(n, wide.astype(np.float64)), 1e-4, 1e-5),
        (chebys_each, "chebys", (n, wide), sp.eval_chebys(n, wide.astype(np.float64)), 1e-4, 1e-5),
        (sh_chebyt_each, "sh_chebyt", (n, np.abs(x)), sp.eval_sh_chebyt(n, np.abs(x).astype(np.float64)), 5e-4, 1e-5),
        (sh_chebyu_each, "sh_chebyu", (n, np.abs(x)), sp.eval_sh_chebyu(n, np.abs(x).astype(np.float64)), 1e-3, 1e-3),
        (
            sh_legendre_each,
            "sh_legendre",
            (n, np.abs(x)),
            sp.eval_sh_legendre(n, np.abs(x).astype(np.float64)),
            5e-4,
            1e-5,
        ),
        (hermite_each, "hermite", (n, wide), sp.eval_hermite(n, wide.astype(np.float64)), 1e-4, 1e-3),
        (hermitenorm_each, "hermitenorm", (n, wide), sp.eval_hermitenorm(n, wide.astype(np.float64)), 1e-4, 1e-3),
        (laguerre_each, "laguerre", (n, positive), sp.eval_laguerre(n, positive.astype(np.float64)), 2e-4, 1e-4),
        (legendre_each, "legendre", (n, x), sp.eval_legendre(n, x.astype(np.float64)), 5e-4, 1e-5),
    )
    for device in krn.devices():
        for kernel_fn, name, arrays, expected, rtol, atol in cases:
            out = np.zeros(arrays[0].size, np.float32)
            if launched(device, kernel_fn, name, *arrays, out):
                within(out, expected.astype(np.float32), name, rtol=rtol, atol=atol)


def test_scipy_parameterized_families_match_scipy_on_every_device() -> None:
    n = _degrees(11)
    x = _unit(12)
    positive = _span(13, 0.0, 15.0)
    alpha = _span(14, 0.5, 3.0)
    beta = _span(15, -0.5, 2.0)
    shape_p = _span(16, 0.5, 3.0)
    shape_q = _span(17, 0.5, 2.0)
    cases = (
        (
            gegenbauer_each,
            "gegenbauer",
            (n, alpha, x),
            sp.eval_gegenbauer(n, alpha.astype(np.float64), x.astype(np.float64)),
            1e-4,
            1e-3,
        ),
        (
            genlaguerre_each,
            "genlaguerre",
            (n, alpha, positive),
            sp.eval_genlaguerre(n, alpha.astype(np.float64), positive.astype(np.float64)),
            2e-3,
            1e-2,
        ),
        (
            jacobi_each,
            "jacobi",
            (n, alpha, beta, x),
            sp.eval_jacobi(n, alpha.astype(np.float64), beta.astype(np.float64), x.astype(np.float64)),
            3e-4,
            5e-3,
        ),
        (
            sh_jacobi_each,
            "sh_jacobi",
            (n, shape_p, shape_q, np.abs(x)),
            sp.eval_sh_jacobi(n, shape_p.astype(np.float64), shape_q.astype(np.float64), np.abs(x).astype(np.float64)),
            1e-4,
            1e-5,
        ),
    )
    for device in krn.devices():
        for kernel_fn, name, arrays, expected, rtol, atol in cases:
            out = np.zeros(arrays[0].size, np.float32)
            if launched(device, kernel_fn, name, *arrays, out):
                within(out, expected.astype(np.float32), name, rtol=rtol, atol=atol)


def test_torch_names_match_their_scipy_forms_and_closed_forms_on_every_device() -> None:
    n = _degrees(21)
    x = _unit(22)
    wide = _span(23, -6.0, 6.0)
    theta = np.arccos(x.astype(np.float64))
    unit = (x + 1.0) * 0.5  # the shifted kinds take [0, 1], where 2x - 1 lies in the closed forms' domain
    shifted_theta = np.arccos(2.0 * unit.astype(np.float64) - 1.0)
    cases = (
        (torch_chebyshev_t_each, "chebyshev_polynomial_t", (x, n), sp.eval_chebyt(n, x.astype(np.float64)), 5e-4, 1e-5),
        (torch_chebyshev_u_each, "chebyshev_polynomial_u", (x, n), sp.eval_chebyu(n, x.astype(np.float64)), 2e-4, 1e-5),
        (
            torch_chebyshev_v_each,
            "chebyshev_polynomial_v",
            (x, n),
            np.cos((n + 0.5) * theta) / np.cos(theta / 2),
            5e-4,
            1e-5,
        ),
        (
            torch_chebyshev_w_each,
            "chebyshev_polynomial_w",
            (x, n),
            np.sin((n + 0.5) * theta) / np.sin(theta / 2),
            5e-4,
            1e-5,
        ),
        (
            torch_shifted_t_each,
            "shifted_chebyshev_polynomial_t",
            (unit, n),
            sp.eval_sh_chebyt(n, unit.astype(np.float64)),
            5e-4,
            1e-5,
        ),
        (
            torch_shifted_u_each,
            "shifted_chebyshev_polynomial_u",
            (unit, n),
            sp.eval_sh_chebyu(n, unit.astype(np.float64)),
            2e-4,
            1e-5,
        ),
        (
            torch_shifted_v_each,
            "shifted_chebyshev_polynomial_v",
            (unit, n),
            np.cos((n + 0.5) * shifted_theta) / np.cos(shifted_theta / 2),
            5e-4,
            1e-5,
        ),
        (
            torch_shifted_w_each,
            "shifted_chebyshev_polynomial_w",
            (unit, n),
            np.sin((n + 0.5) * shifted_theta) / np.sin(shifted_theta / 2),
            5e-4,
            1e-5,
        ),
        (
            torch_hermite_h_each,
            "hermite_polynomial_h",
            (wide, n),
            sp.eval_hermite(n, wide.astype(np.float64)),
            1e-4,
            1e-3,
        ),
        (
            torch_hermite_he_each,
            "hermite_polynomial_he",
            (wide, n),
            sp.eval_hermitenorm(n, wide.astype(np.float64)),
            1e-4,
            1e-3,
        ),
        (
            torch_laguerre_l_each,
            "laguerre_polynomial_l",
            (np.abs(wide), n),
            sp.eval_laguerre(n, np.abs(wide).astype(np.float64)),
            2e-4,
            1e-4,
        ),
        (torch_legendre_p_each, "legendre_polynomial_p", (x, n), sp.eval_legendre(n, x.astype(np.float64)), 5e-4, 1e-5),
    )
    for device in krn.devices():
        for kernel_fn, name, arrays, expected, rtol, atol in cases:
            out = np.zeros(arrays[1].size, np.float32)
            if launched(device, kernel_fn, name, *arrays, out):
                within(out, np.asarray(expected, np.float64).astype(np.float32), name, rtol=rtol, atol=atol)


def test_a_negative_degree_gives_zero_on_every_device() -> None:
    n = np.array([-1, -3, -2, 0], np.int32)
    x = np.array([0.3, 0.3, 0.3, 0.3], np.float32)
    for device in krn.devices():
        out = np.zeros_like(x)
        if launched(device, chebyt_each, "chebyt", n, x, out):
            np.testing.assert_array_equal(out, np.array([0.0, 0.0, 0.0, 1.0], np.float32))


def test_a_hermite_polynomial_past_the_type_is_the_infinity_of_its_sign_on_every_device() -> None:
    # at x = 2**24 the terms of degree 6 and up are past float32: 2 infinite terms in a row once made a NaN
    n = np.array([5, 6, 7, 8, 9, 7, 8, 12], np.int32)
    x = np.array([2.0**24] * 5 + [-(2.0**24)] * 2 + [2.0**11], np.float32)
    with np.errstate(over="ignore"):
        wants = [sp.eval_hermite(n, x.astype(np.float64)), sp.eval_hermitenorm(n, x.astype(np.float64))]
    for device in krn.devices():
        for name, each, want in zip(("hermite", "hermitenorm"), (hermite_each, hermitenorm_each), wants, strict=True):
            out = np.zeros(n.size, np.float32)
            if not launched(device, each, name, n, x, out):
                continue
            past = np.abs(want) > np.finfo(np.float32).max
            assert np.array_equal(out[past], np.sign(want[past]) * np.inf), (device.target.arch, name, out)
            assert np.allclose(out[~past], want[~past], rtol=1e-5, atol=0), (device.target.arch, name, out)
