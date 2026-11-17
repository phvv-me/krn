"""A tiled GEMM with float32 accumulation at every ragged shape of M, N and K in 1, 15, 16, 17, 127, 129 and 257, on
every device `krn.devices()` lists, under two tile shapes. The inputs are integers from -4 to 4, so each product and
each partial sum is an integer below 2**24 that float32 holds exactly: the device result must equal the integer
product bit for bit, whatever order the sums run in. A device that refuses the tile kernel by name counts those launches
as not run, through tests.helpers.named_refusals, and never as a pass; the CPU runs them, each chunk of blocks staging
into its own shared arrays."""

import itertools

import numpy as np

import krn
from krn import Const, block, empty, kernel, pipelined, struct, zeros
from krn import types as T
from krn.runtime.api import Device
from tests.helpers.named_refusals import ran

EDGES = (1, 15, 16, 17, 127, 129, 257)


@struct
class Tiling:
    bm: Const[int] = 16
    bn: Const[int] = 16
    bk: Const[int] = 8


@kernel
def matmul(t: Tiling, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc.to(a.dtype)
    return c


def product(device: Device, tiling: Tiling, a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """The device product of a and b, or None when the device refuses the tile kernel by name."""
    out = []
    if ran(device, lambda: out.append(matmul[device](tiling, a, b).numpy())):
        return out[0]
    return None


def test_a_tile_matmul_is_exact_at_every_ragged_shape_on_every_device() -> None:
    rng = np.random.default_rng(20261113)
    for device in krn.devices():
        for tiling in (Tiling(bm=16, bn=16, bk=8), Tiling(bm=32, bn=32, bk=32)):
            for m, n, k in itertools.product(EDGES, repeat=3):
                a = rng.integers(-4, 5, (m, k)).astype(np.float32)
                b = rng.integers(-4, 5, (k, n)).astype(np.float32)
                c = product(device, tiling, a, b)
                if c is None:
                    continue
                want = (a.astype(np.int64) @ b.astype(np.int64)).astype(np.float32)
                np.testing.assert_array_equal(c, want, err_msg=f"{m}x{k} @ {k}x{n} on {device}, tile {tiling}")
