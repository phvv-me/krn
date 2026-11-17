"""A GEMM written once as a template: configuration in brackets, data in parentheses, float type by the target

`gemm[device](a, b, c)` uses the configuration defaults, and `gemm[Tiling(bm=64, bn=64, bk=16)][device](a, b, c)`
chooses another. The brackets chain in either order, and the device they name is where the NumPy arguments are copied
to; the body supplies the geometry, so the launch is inferred from the output and the tile. The first parameter is the
configuration because it is a `@struct` of `Const` fields, and each distinct configuration is its own specialization
in the cache. The float type is the other half of the template: the operands carry the type `F` and the result the
type `A`, so one kernel serves float16 and float32 alike. The selector `T.fp.mmax(16)` names a type by the
machine instead, the 16-bit float with the most mantissa bits that the target stores, and the example logs what it
resolves to on the card it runs on. It does not allocate or launch in that type, since a template that names a
selector runs wherever the target stores a float of that width.

Milestone: 6
Topics: templates, configuration, float type selectors, targets
Needs: 600_dense_write_a_tiled_gemm
"""

import logging

import numpy as np

import krn
from krn import Const, Matrix, block, kernel, pipelined, struct, zeros
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("610_dense_write_one_gemm_as_a_template")


@struct
class Tiling:
    bm: Const[int] = 128
    bn: Const[int] = 128
    bk: Const[int] = 32


@kernel
def gemm[F: T.fp, A: T.fp](t: Tiling, a: Matrix[F], b: Matrix[F], c: Matrix[A]) -> None:
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.acc(a.dtype), t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc.to(c.dtype)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)  # seed 0

    a_host = rng.standard_normal((128, 96)).astype(np.float16)
    b_host = rng.standard_normal((96, 128)).astype(np.float16)
    c = np.zeros((128, 128), np.float16)
    gemm[device](a_host, b_host, c)  # the defaults: one 128 by 128 tile, three steps of 32 along K
    want = a_host.astype(np.float32) @ b_host.astype(np.float32)
    np.testing.assert_allclose(c.astype(np.float32), want, rtol=2**-10, atol=1e-3)
    log.info("%s float16 gemm with the default configuration agrees with numpy", level)

    a_host = rng.standard_normal((130, 70)).astype(np.float32)  # ragged against 64 by 64 tiles
    b_host = rng.standard_normal((70, 66)).astype(np.float32)
    c = np.zeros((130, 66), np.float32)
    gemm[Tiling(bm=64, bn=64, bk=16)][device](a_host, b_host, c)
    want = a_host.astype(np.float64) @ b_host.astype(np.float64)
    tolerance = (
        70 * np.finfo(np.float32).eps * np.abs(want).max()
    )  # 70 additions, each rounded once at the result's scale
    error = np.abs(c - want).max()
    assert error <= tolerance, f"max abs error {error:.3g} > {tolerance:.3g}"
    log.info("%s float32 gemm 130x70x66 with 64 by 64 tiles: max abs error %.3g <= %.3g", level, error, tolerance)

    try:
        resolved = T.name(T.fp.mmax(16).resolve(device.target))
    except TargetError as refusal:  # the CPU stores no 16-bit float, so the selector has nothing to pick
        assert device.target.vendor == "cpu" and f"not available on {device.target.arch}" in str(refusal), str(refusal)
        log.info("%s T.fp.mmax(16) is refused by name: %s", level, refusal.instead)
    else:
        log.info("%s T.fp.mmax(16) resolves to %s on this card", level, resolved)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
