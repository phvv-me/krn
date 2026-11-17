"""An f16 GEMM takes the matrix route where the device's matrix unit multiplies float16 blocks into float32, and its
result agrees with NumPy float64 within the float32 accumulation bound. The route is read from `explain()`, not from
printed text.

Operand rounding: the operands are float16 values from the start, so both the kernel and the float64 reference multiply
the same numbers; the bound k * 2**-24 * |A| |B| covers float32 accumulation and nothing else.

On NVIDIA devices from sm_80 (and on Apple) the route must read `mma`. On any other device it must read `fma`, with the
reason the explanation gives, so the fold is never taken silently.
"""

import numpy as np
import pytest

import krn
from krn import Const, block, empty, kernel, pipelined, struct, zeros
from krn import types as T


@struct
class Tiling:
    bm: Const[int] = 32
    bn: Const[int] = 32
    bk: Const[int] = 16


@kernel
def product(t: Tiling, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


def takes_matrix_unit(device) -> bool:
    return device.target.vendor == "apple" or (device.target.vendor == "nv" and device.target.sm >= 80)


def dot_route(device, a, b) -> tuple[str, str]:
    """The route and reason of the product's dot, as the explanation on this device reports them."""
    rows = [row for row in product.explain(Tiling(), a, b).decisions if row[0].startswith("dot")]
    assert len(rows) == 1, rows
    return rows[0][1], rows[0][2]


@pytest.mark.parametrize("size", [64, 256])
def test_f16_gemm_takes_the_matrix_route_on_each_device(size: int) -> None:
    rng = np.random.default_rng(size)
    a16 = rng.standard_normal((size, size)).astype(np.float16)
    b16 = rng.standard_normal((size, size)).astype(np.float16)
    exact = a16.astype(np.float64) @ b16.astype(np.float64)
    bound = size * 2.0**-24 * (np.abs(a16.astype(np.float64)) @ np.abs(b16.astype(np.float64)))
    for device in krn.devices():
        with krn.configure(device=device.token):
            a, b = krn.tensor(a16, device=device), krn.tensor(b16, device=device)
            route, reason = dot_route(device, a, b)
            if takes_matrix_unit(device):
                assert route == "mma", (device.target.arch, route, reason)
            else:
                assert route == "fma" and reason, (device.target.arch, route, reason)
            c = product(Tiling(), a, b).numpy().astype(np.float64)
        assert np.all(np.abs(c - exact) <= bound + 1e-30), (device.target.arch, route)
