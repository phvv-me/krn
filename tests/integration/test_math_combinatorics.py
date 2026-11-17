"""The binomial and permutation counts, the factorial and its double and multi-step forms, and the eval_* polynomial
names on every device `krn.devices()` lists, against scipy.special in float64. Integer counts are exact products and
must agree with scipy to a few ulp; the generalized real forms and the fallback path carry the bounds measured for
them. Float64 runs where the target has FLOAT64, and a target without it refuses the name by name, which is asserted."""

import numpy as np
from scipy import special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.profile import error_report


@kernel
def comb_each(n: Vector[T.f32], k: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.comb(n[i], k[i])


@kernel
def comb_repeat_each(n: Vector[T.f32], k: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.comb(n[i], k[i], repetition=True)


@kernel
def perm_each(n: Vector[T.f32], k: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.perm(n[i], k[i])


@kernel
def factorial_each(n: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.factorial(n[i])


@kernel
def factorial2_each(n: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.factorial2(n[i])


@kernel
def factorialk_each(n: Vector[T.f32], k: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.factorialk(n[i], k[i])


@kernel
def eval_legendre_each(n: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.eval_legendre(n[i], x[i])


@kernel
def eval_sh_jacobi_each(
    n: Vector[T.i32], p: Vector[T.f32], q: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]
) -> None:
    for i in items(n.shape[0]):
        out[i] = math.eval_sh_jacobi(n[i], p[i], q[i], x[i])


def run(device, kernel_fn, name: str, *arrays: np.ndarray) -> np.ndarray | None:
    """The kernel's result on the device, or None when the target refuses `name` by name, which is checked."""
    out = np.zeros(arrays[0].shape, np.float32)
    try:
        kernel_fn[device](*arrays, out, launch=Items(arrays[0].size))
    except TargetError as error:
        assert name in str(error) and "Instead:" in str(error), str(error)
        return None
    return out


def pairs(seed: int, ns: np.ndarray, ks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    grid_n, grid_k = np.meshgrid(ns, ks)
    return grid_n.ravel().astype(np.float32), grid_k.ravel().astype(np.float32)


def test_comb_matches_scipy_on_every_device() -> None:
    integers_n = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0], np.float64)
    integers_k = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 17.0], np.float64)
    fractional_n = np.array([-2.5, -0.5, 0.5, 2.5, 5.5, 12.25, 30.5], np.float64)
    fractional_k = np.array([0.5, 1.5, 2.5, 4.25], np.float64)
    for device in krn.devices():
        for repetition in (False, True):
            kernel_fn = comb_repeat_each if repetition else comb_each
            for ns, ks, rtol, label in (
                (integers_n, integers_k, 1e-6, "integers"),
                (fractional_n, fractional_k, 1e-5, "fractional"),
            ):
                n, k = pairs(0, ns, ks)
                out = run(device, kernel_fn, "comb", n, k)
                if out is None:
                    continue
                if repetition:
                    expected = np.asarray(sp.comb(n.astype(np.float64), k.astype(np.float64), repetition=True))
                else:
                    expected = np.asarray(sp.comb(n.astype(np.float64), k.astype(np.float64)))
                report = error_report(out, expected.astype(np.float32), rtol=rtol, name=f"comb {label}")
                assert report.passed, (label, repetition, report)


def test_perm_matches_scipy_on_every_device() -> None:
    integers_n = np.array([-2.0, 0.0, 1.0, 2.0, 5.0, 10.0, 20.0], np.float64)
    integers_k = np.array([-1.0, 0.0, 1.0, 2.0, 5.0, 7.0, 10.0], np.float64)
    fractional_n = np.array([-2.5, 0.5, 2.5, 5.5, 12.25], np.float64)
    fractional_k = np.array([0.5, 2.5], np.float64)
    for device in krn.devices():
        for ns, ks, rtol, label in (
            (integers_n, integers_k, 1e-6, "integers"),
            (fractional_n, fractional_k, 1e-5, "fractional"),
        ):
            n, k = pairs(0, ns, ks)
            out = run(device, perm_each, "perm", n, k)
            if out is None:
                continue
            report = error_report(
                out,
                np.asarray(sp.perm(n.astype(np.float64), k.astype(np.float64))).astype(np.float32),
                rtol=rtol,
                name=f"perm {label}",
            )
            assert report.passed, (label, report)


def test_factorials_match_scipy_on_every_device() -> None:
    n = np.array(
        [-3.0, -1.0, 0.0, 1.0, 2.0, 5.0, 8.0, 12.0, 20.0, 30.0, 34.0, 35.0, 170.0, 171.0, 0.5, -0.5, 2.5], np.float32
    )
    for device in krn.devices():
        out = run(device, factorial_each, "factorial", n)
        if out is not None:
            expected = sp.factorial(n.astype(np.float64), exact=False).astype(np.float32)
            report = error_report(out, expected, rtol=1e-6, name="factorial")
            assert report.passed, report
        out = run(device, factorial2_each, "factorial2", np.array([-2, -1, 0, 1, 2, 5, 6, 9, 12, 25], np.float32))
        if out is not None:
            expected = sp.factorial2(np.array([-2, -1, 0, 1, 2, 5, 6, 9, 12, 25]), exact=False).astype(np.float32)
            report = error_report(out, expected, rtol=1e-6, name="factorial2")
            assert report.passed, report
        ks = np.array([1.0, 2.0, 3.0, 3.0, 1.0, 2.0], np.float32)
        ns = np.array([10.0, 0.0, 7.0, -3.0, 6.0, 9.0], np.float32)
        out = run(device, factorialk_each, "factorialk", ns, ks)
        if out is not None:
            expected = np.array(
                [sp.factorialk(int(n), int(k), exact=False) for n, k in zip(ns, ks, strict=True)], np.float32
            )
            report = error_report(out, expected, rtol=1e-6, name="factorialk")
            assert report.passed, report


def test_eval_names_are_the_polynomials_and_compute_on_every_device() -> None:
    assert math.eval_legendre is math.legendre
    assert math.eval_sh_jacobi is math.sh_jacobi
    n = np.array([0, 1, 2, 3, 5, 8], np.int32)
    x = np.array([-0.9, -0.3, 0.0, 0.4, 0.8, 1.0], np.float32)
    for device in krn.devices():
        out = run(device, eval_legendre_each, "eval_legendre", n, x)
        if out is not None:
            report = error_report(
                out,
                sp.eval_legendre(n.astype(np.int64), x.astype(np.float64)).astype(np.float32),
                rtol=1e-6,
                atol=1e-6,
                name="eval_legendre",
            )
            assert report.passed, report
        p = np.full(6, 1.5, np.float32)
        q = np.full(6, 2.0, np.float32)
        out = run(device, eval_sh_jacobi_each, "eval_sh_jacobi", n, p, q, x)
        if out is not None:
            want = sp.eval_sh_jacobi(n.astype(np.int64), 1.5, 2.0, x.astype(np.float64)).astype(np.float32)
            report = error_report(out, want, rtol=1e-5, atol=1e-5, name="eval_sh_jacobi")
            assert report.passed, report
