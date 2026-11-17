"""The Stirling numbers of the second kind on every device `krn.devices()` lists, against scipy.special.stirling2 with
exact=False on the grid 0 <= n <= 12, 0 <= k <= 13 (zero above the diagonal, and S(0, 0) = 1), and the zeros for a
negative argument. Float32 runs everywhere; float64 runs where the target has FLOAT64, and a target without it refuses
the name, which the test asserts by name and by its remedy."""

import numpy as np
import pytest
from scipy import special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.profile import error_report


@kernel
def stirling2_32_each(n: Vector[T.f32], k: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.stirling2(n[i], k[i])


@kernel
def stirling2_64_each(n: Vector[T.f64], k: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.stirling2(n[i], k[i])


def test_stirling2_matches_scipy_on_every_device() -> None:
    grid_n, grid_k = np.meshgrid(np.arange(0, 13, dtype=np.float64), np.arange(0, 14, dtype=np.float64), indexing="ij")
    n = np.concatenate([grid_n.ravel(), np.array([-1.0, 3.0, 4.0])])
    k = np.concatenate([grid_k.ravel(), np.array([2.0, -1.0, 5.0])])
    want = np.array([float(sp.stirling2(int(a), int(b), exact=False)) for a, b in zip(n, k, strict=True)])
    for device in krn.devices():
        n32, k32 = n.astype(np.float32), k.astype(np.float32)
        out = np.zeros_like(n32)
        stirling2_32_each[device](n32, k32, out, launch=Items(n32.size))
        report = error_report(out, want.astype(np.float32), rtol=2e-4, atol=1.0, name="stirling2 f32")
        assert report.passed, report
        if Feature.FLOAT64 in device.target.features:
            out64 = np.zeros_like(n)
            stirling2_64_each[device](n, k, out64, launch=Items(n.size))
            np.testing.assert_array_equal(out64, want, err_msg="stirling2 float64 is exact for 0 <= n <= 12")
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                stirling2_64_each[device](n, k, np.zeros_like(n), launch=Items(n.size))
            assert "Instead:" in str(refused.value), str(refused.value)
