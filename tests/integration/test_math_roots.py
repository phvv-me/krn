"""The Gauss quadrature rules of scipy.special's roots_* functions on every device `krn.devices()` lists, against
scipy.special in float64: the nodes in ascending order and the weights, for the sizes each family was measured on. Node
errors are bounded relative to max(|x|, 1), so the Laguerre nodes, which reach about 4n, are judged by their size. A
float32 weight below 1e-30 is outside what float32 holds, so it is checked against zero instead of relatively. Float64
runs where the target has FLOAT64, and a target without it refuses the name by name, which the test asserts together
with the remedy (pass dtype=np.float32)."""

import numpy as np
import pytest
from scipy import special as sp

import krn
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.math import roots as R

ALL = (1, 2, 3, 5, 10, 20, 40, 64)
UP_TO_40 = (1, 2, 3, 5, 10, 20, 30, 40)
FAMILIES = (
    ("roots_legendre", R.roots_legendre, sp.roots_legendre, ALL, 5e-7, 1e-4),
    ("roots_sh_legendre", R.roots_sh_legendre, sp.roots_sh_legendre, ALL, 5e-7, 1e-4),
    ("roots_chebyt", R.roots_chebyt, sp.roots_chebyt, ALL, 5e-7, 1e-4),
    ("roots_chebyu", R.roots_chebyu, sp.roots_chebyu, ALL, 5e-7, 1e-4),
    ("roots_chebyc", R.roots_chebyc, sp.roots_chebyc, ALL, 5e-7, 1e-4),
    ("roots_chebys", R.roots_chebys, sp.roots_chebys, ALL, 5e-7, 1e-4),
    ("roots_sh_chebyt", R.roots_sh_chebyt, sp.roots_sh_chebyt, ALL, 5e-7, 1e-4),
    ("roots_sh_chebyu", R.roots_sh_chebyu, sp.roots_sh_chebyu, ALL, 5e-7, 1e-4),
    ("roots_hermite", R.roots_hermite, sp.roots_hermite, ALL, 2e-6, 1e-4),
    ("roots_hermitenorm", R.roots_hermitenorm, sp.roots_hermitenorm, ALL, 2e-6, 1e-4),
    ("roots_laguerre", R.roots_laguerre, sp.roots_laguerre, UP_TO_40, 1e-6, 1e-4),
    (
        "roots_genlaguerre_a0.5",
        lambda n, **kw: R.roots_genlaguerre(n, 0.5, **kw),
        lambda n: sp.roots_genlaguerre(n, 0.5),
        UP_TO_40,
        1e-6,
        1e-4,
    ),
    (
        "roots_genlaguerre_a2",
        lambda n, **kw: R.roots_genlaguerre(n, 2.0, **kw),
        lambda n: sp.roots_genlaguerre(n, 2.0),
        UP_TO_40,
        1e-6,
        1e-4,
    ),
    (
        "roots_jacobi_a0.5_b1.5",
        lambda n, **kw: R.roots_jacobi(n, 0.5, 1.5, **kw),
        lambda n: sp.roots_jacobi(n, 0.5, 1.5),
        UP_TO_40,
        2e-7,
        2e-4,
    ),
    (
        "roots_jacobi_a0_b0",
        lambda n, **kw: R.roots_jacobi(n, 0.0, 0.0, **kw),
        lambda n: sp.roots_jacobi(n, 0.0, 0.0),
        UP_TO_40,
        2e-7,
        2e-4,
    ),
    (
        "roots_gegenbauer_a1.5",
        lambda n, **kw: R.roots_gegenbauer(n, 1.5, **kw),
        lambda n: sp.roots_gegenbauer(n, 1.5),
        UP_TO_40,
        2e-7,
        2e-4,
    ),
    (
        "roots_sh_jacobi_p1.5_q0.5",
        lambda n, **kw: R.roots_sh_jacobi(n, 1.5, 0.5, **kw),
        lambda n: sp.roots_sh_jacobi(n, 1.5, 0.5),
        UP_TO_40,
        2e-7,
        2e-4,
    ),
)


@pytest.mark.parametrize(("name", "ours", "reference", "sizes", "node_rtol32", "weight_rtol32"), FAMILIES)
def test_rule_matches_scipy_on_every_device(
    name: str, ours, reference, sizes: tuple[int, ...], node_rtol32: float, weight_rtol32: float
) -> None:
    for n in sizes:
        want_x, want_w = reference(n)
        representable = want_w >= 1e-30
        for device in krn.devices():
            x32, w32 = ours(n, dtype=np.float32, device=device)
            scale32 = np.maximum(np.abs(want_x), 1.0)
            assert np.all(np.abs(x32.numpy() - want_x.astype(np.float32)) <= node_rtol32 * scale32), (name, "nodes", n)
            got_w = w32.numpy()
            np.testing.assert_allclose(
                got_w[representable],
                want_w[representable].astype(np.float32),
                rtol=weight_rtol32,
                atol=0.0,
                err_msg=f"{name} weights float32 n={n}",
            )
            np.testing.assert_allclose(
                got_w[~representable], want_w[~representable].astype(np.float32), rtol=0.0, atol=1e-30
            )
            if Feature.FLOAT64 in device.target.features:
                x64, w64 = ours(n, dtype=np.float64, device=device)
                scale64 = np.maximum(np.abs(want_x), 1.0)
                assert np.all(np.abs(x64.numpy() - want_x) <= 1e-14 * scale64), (name, "nodes float64", n)
                np.testing.assert_allclose(w64.numpy(), want_w, rtol=1e-10, atol=0.0, err_msg=f"{name} weights n={n}")
            else:
                with pytest.raises(TargetError, match="is not available on") as refused:
                    ours(n, dtype=np.float64, device=device)
                assert "Instead:" in str(refused.value), str(refused.value)


def test_an_empty_rule_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one node"):
        R.roots_legendre(0)
