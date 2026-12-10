"""A GEMM written once as a template: tile sizes in brackets, float type by the target

`gemm(a, b)` uses the tile sizes' defaults, and `gemm[64, 64, 16](a, b)` chooses others: the ints in the brackets fill
the int parameters that have defaults, in their order. The NumPy arguments are copied to the current device; the body
supplies the geometry, so the launch is inferred from the output and the tile. The compiler keys each tile size as a
constant, since a tile extent needs one, so each distinct set of sizes is its own specialization in the cache. The float
type is the other half of the template: the operands carry the type `F` and the result the type `A`, so one kernel
serves float16 and float32 alike. The selector `T.fp.mmax(16)` names a type by the machine instead, the 16-bit float
with the most mantissa bits that the target stores, and the example logs what it resolves to on the card it runs on. It
does not allocate or launch in that type, since a template that names a selector runs wherever the target stores a float
of that width.

Milestone: 6
Topics: templates, tile sizes in brackets, float type selectors, targets
Needs: 600_dense_write_a_tiled_gemm
"""

import logging

import numpy as np

import krn
from krn import Matrix, block, empty, kernel, pipelined, zeros
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("610_dense_write_one_gemm_as_a_template")


@kernel
def gemm[F: T.fp](a: Matrix[F], b: Matrix[F], bm=128, bn=128, bk=32) -> Matrix[F]:
    c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    rows, cols = block.tile(bm, bn)
    acc = zeros(T.acc(a.dtype), bm, bn)
    for ks in pipelined(a.shape[1], bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)  # seed 0

    a_host = rng.standard_normal((128, 96)).astype(np.float16)
    b_host = rng.standard_normal((96, 128)).astype(np.float16)
    c = gemm(a_host, b_host).numpy()  # the defaults: one 128 by 128 tile, three steps of 32 along K
    want = a_host.astype(np.float32) @ b_host.astype(np.float32)
    np.testing.assert_allclose(c.astype(np.float32), want, rtol=2**-10, atol=1e-3)
    log.info("%s float16 gemm with the default tile sizes agrees with numpy", level)

    a_host = rng.standard_normal((130, 70)).astype(np.float32)  # ragged against 64 by 64 tiles
    b_host = rng.standard_normal((70, 66)).astype(np.float32)
    c = gemm[64, 64, 16](a_host, b_host).numpy()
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
