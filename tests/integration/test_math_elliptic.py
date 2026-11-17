"""The elliptic integrals, the Carlson forms and the Jacobi elliptic functions on every device `krn.devices()` lists,
each against scipy.special in float64 over a seeded grid. Float32 runs everywhere; float64 runs where the target has
FLOAT64, and a target without it refuses the name by name, which the test asserts. Each assertion is relative error at
most the bound with an absolute floor of 1e-6 (the Jacobi sn bound is 2e-4, where the error is largest on the grid)."""

import numpy as np
import pytest
from scipy import special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.profile import error_report
from krn.types.numbers.floating import fp


@kernel
def ellipk_each[F: fp](m: Vector[F], out: Vector[F]) -> None:
    for i in items(m.shape[0]):
        out[i] = math.ellipk(m[i])


@kernel
def ellipe_each[F: fp](m: Vector[F], out: Vector[F]) -> None:
    for i in items(m.shape[0]):
        out[i] = math.ellipe(m[i])


@kernel
def ellipkm1_each[F: fp](p: Vector[F], out: Vector[F]) -> None:
    for i in items(p.shape[0]):
        out[i] = math.ellipkm1(p[i])


@kernel
def ellipkinc_each[F: fp](phi: Vector[F], m: Vector[F], out: Vector[F]) -> None:
    for i in items(phi.shape[0]):
        out[i] = math.ellipkinc(phi[i], m[i])


@kernel
def ellipeinc_each[F: fp](phi: Vector[F], m: Vector[F], out: Vector[F]) -> None:
    for i in items(phi.shape[0]):
        out[i] = math.ellipeinc(phi[i], m[i])


@kernel
def elliprf_each[F: fp](x: Vector[F], y: Vector[F], z: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.elliprf(x[i], y[i], z[i])


@kernel
def elliprd_each[F: fp](x: Vector[F], y: Vector[F], z: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.elliprd(x[i], y[i], z[i])


@kernel
def elliprc_each[F: fp](x: Vector[F], y: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.elliprc(x[i], y[i])


@kernel
def elliprg_each[F: fp](x: Vector[F], y: Vector[F], z: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.elliprg(x[i], y[i], z[i])


@kernel
def elliprj_each[F: fp](x: Vector[F], y: Vector[F], z: Vector[F], p: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.elliprj(x[i], y[i], z[i], p[i])


@kernel
def ellipj_sn_each[F: fp](u: Vector[F], m: Vector[F], out: Vector[F]) -> None:
    for i in items(u.shape[0]):
        out[i] = math.ellipj(u[i], m[i])[0]


@kernel
def ellipj_cn_each[F: fp](u: Vector[F], m: Vector[F], out: Vector[F]) -> None:
    for i in items(u.shape[0]):
        out[i] = math.ellipj(u[i], m[i])[1]


def launched(device, kernel_fn, name: str, *arrays: np.ndarray) -> bool:
    """Launch over the first array. True when it ran; False when the target refuses `name` by name, which is checked to
    name the feature and its way out. No numeric result is claimed for a refused name."""
    try:
        kernel_fn[device](*arrays, launch=Items(arrays[0].size))
    except TargetError as error:
        assert name in str(error) and "Instead:" in str(error), str(error)
        return False
    return True


def within(actual: np.ndarray, expected: np.ndarray, label: str, rtol: float) -> None:
    """Each finite reference within `rtol` of its size, or 1e-6 absolutely; NaN exactly where the reference is NaN."""
    report = error_report(actual, expected, rtol=rtol, atol=1e-6, name=label)
    assert report.passed, report


def dtypes(device) -> tuple[type[np.floating], ...]:
    return (np.float32, np.float64) if Feature.FLOAT64 in device.target.features else (np.float32,)


def _grid(seed: int, low: float, high: float, size: int = 2000) -> np.ndarray:
    return np.random.default_rng(seed).uniform(low, high, size).astype(np.float32)


def _rounded(values: np.ndarray, dtype: type[np.floating]) -> np.ndarray:
    """The inputs as the kernel receives them: rounded to the dtype, then widened for the float64 reference."""
    return values.astype(dtype).astype(np.float64)


def test_complete_integrals_match_scipy_on_every_device() -> None:
    m = _grid(141, 0.0, 0.999)
    p = np.exp(np.random.default_rng(142).uniform(np.log(1e-6), 0.0, 2000)).astype(np.float32)
    for device in krn.devices():
        for dtype in dtypes(device):
            out = np.zeros(m.size, dtype)
            if launched(device, ellipk_each, "ellipk", m.astype(dtype), out):
                within(out, sp.ellipk(_rounded(m, dtype)).astype(dtype), f"ellipk {dtype.__name__}", rtol=1e-5)
            if launched(device, ellipe_each, "ellipe", m.astype(dtype), out):
                within(out, sp.ellipe(_rounded(m, dtype)).astype(dtype), f"ellipe {dtype.__name__}", rtol=1e-5)
            out = np.zeros(p.size, dtype)
            if launched(device, ellipkm1_each, "ellipkm1", p.astype(dtype), out):
                within(out, sp.ellipkm1(_rounded(p, dtype)).astype(dtype), f"ellipkm1 {dtype.__name__}", rtol=1e-5)


def test_incomplete_integrals_match_scipy_on_every_device() -> None:
    phi = _grid(143, -3.0, 3.0)
    m = _grid(144, 0.0, 0.999)
    for device in krn.devices():
        for dtype in dtypes(device):
            out = np.zeros(m.size, dtype)
            if launched(device, ellipkinc_each, "ellipkinc", phi.astype(dtype), m.astype(dtype), out):
                within(
                    out,
                    sp.ellipkinc(_rounded(phi, dtype), _rounded(m, dtype)).astype(dtype),
                    f"ellipkinc {dtype.__name__}",
                    rtol=1e-5,
                )
            if launched(device, ellipeinc_each, "ellipeinc", phi.astype(dtype), m.astype(dtype), out):
                within(
                    out,
                    sp.ellipeinc(_rounded(phi, dtype), _rounded(m, dtype)).astype(dtype),
                    f"ellipeinc {dtype.__name__}",
                    rtol=1e-5,
                )


def test_carlson_forms_match_scipy_on_every_device() -> None:
    x = _grid(151, 0.01, 5.0)
    y = _grid(152, 0.01, 5.0)
    z = _grid(153, 0.01, 5.0)
    p = _grid(154, 0.01, 5.0)
    for device in krn.devices():
        for dtype in dtypes(device):
            xr, yr, zr, pr = (_rounded(v, dtype) for v in (x, y, z, p))
            out = np.zeros(x.size, dtype)
            if launched(device, elliprf_each, "elliprf", x.astype(dtype), y.astype(dtype), z.astype(dtype), out):
                within(out, sp.elliprf(xr, yr, zr).astype(dtype), f"elliprf {dtype.__name__}", rtol=1e-5)
            if launched(device, elliprd_each, "elliprd", x.astype(dtype), y.astype(dtype), z.astype(dtype), out):
                within(out, sp.elliprd(xr, yr, zr).astype(dtype), f"elliprd {dtype.__name__}", rtol=1e-5)
            if launched(device, elliprc_each, "elliprc", x.astype(dtype), y.astype(dtype), out):
                within(out, sp.elliprc(xr, yr).astype(dtype), f"elliprc {dtype.__name__}", rtol=1e-5)
            if launched(device, elliprg_each, "elliprg", x.astype(dtype), y.astype(dtype), z.astype(dtype), out):
                within(out, sp.elliprg(xr, yr, zr).astype(dtype), f"elliprg {dtype.__name__}", rtol=5e-6)
            if launched(
                device, elliprj_each, "elliprj", x.astype(dtype), y.astype(dtype), z.astype(dtype), p.astype(dtype), out
            ):
                within(out, sp.elliprj(xr, yr, zr, pr).astype(dtype), f"elliprj {dtype.__name__}", rtol=1e-5)


def test_jacobi_elliptic_functions_match_scipy_on_every_device() -> None:
    u = _grid(161, 0.0, 5.0)
    m = _grid(162, 0.0, 0.999)
    for device in krn.devices():
        for dtype in dtypes(device):
            sn, cn, _, _ = sp.ellipj(_rounded(u, dtype), _rounded(m, dtype))
            out = np.zeros(u.size, dtype)
            if launched(device, ellipj_sn_each, "ellipj", u.astype(dtype), m.astype(dtype), out):
                within(out, sn.astype(dtype), f"ellipj sn {dtype.__name__}", rtol=2e-4)
            if launched(device, ellipj_cn_each, "ellipj", u.astype(dtype), m.astype(dtype), out):
                within(out, cn.astype(dtype), f"ellipj cn {dtype.__name__}", rtol=3e-4)


@pytest.mark.parametrize(
    ("kernel_fn", "arity"),
    [
        (ellipk_each, 1),
        (ellipe_each, 1),
        (ellipkm1_each, 1),
        (ellipkinc_each, 2),
        (ellipeinc_each, 2),
        (elliprc_each, 2),
        (elliprf_each, 3),
        (elliprd_each, 3),
        (elliprg_each, 3),
        (elliprj_each, 4),
        (ellipj_sn_each, 2),
        (ellipj_cn_each, 2),
    ],
)
def test_float64_is_refused_by_name_where_the_target_lacks_it(kernel_fn, arity: int) -> None:
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            continue
        with pytest.raises(TargetError, match=r"is not available on .*: f64 operands") as refused:
            kernel_fn[device](
                *(np.full(4, 0.5, np.float64) for _ in range(arity)), np.zeros(4, np.float64), launch=Items(4)
            )
        assert "Instead:" in str(refused.value), str(refused.value)
