"""Pipelined matrix multiplication: loads run `stages` tiles ahead, and warp specialization is refused by name

`pipelined(K, bk, stages=..., schedule=...)` overlaps the load of tile i + stages - 1 with the multiply of tile i. The
automatic schedule lets the compiler choose the depth and the schedule from the target, and an explicit `Uniform()`
asks for the plain every-warp-loads form. The example runs the same GEMM body at two depths, including a depth larger
than the number of K tiles, which must still drain every tile. The tiny case is A = [[1, 2], [3, 4]] times
B = [[2, 1], [1, 2]], which is [[4, 5], [10, 11]]; the second case is a ragged float32 product checked against NumPy.
Where the target lacks asynchronous copies (no ASYNC_COPY, as on Apple), depth two is a ring of two stages that plain
loads fill through registers (each step loads the next step's tiles while the product reads this step's), and a depth
above two is refused by name.
The producer and consumer schedule `WarpSpecialized` needs bulk copies, and krn has no lowering for it on any target
yet, so every device refuses it before launch with a TargetError that names it, and the example checks that refusal.

Milestone: 6
Topics: pipelined loops, stages, schedules, refusals before launch
Needs: 600_dense_write_a_tiled_gemm
"""

import logging

import numpy as np

import krn
from krn import Const, Feature, Uniform, WarpSpecialized, block, empty, kernel, pipelined, struct, zeros
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("645_dense_pipeline_gemm_with_async_copies")


@struct
class Matmul:
    bm: Const[int] = 128
    bn: Const[int] = 128
    bk: Const[int] = 32
    stages: Const[int] = 2


@kernel
def gemm(t: Matmul, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk, stages=t.stages, schedule=Uniform()):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


@kernel
def gemm_plain(t: Matmul, a, b):
    """The same body without `stages=`, the plain loop that depth one runs: a one-stage ring is refused."""
    c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk, schedule=Uniform()):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


def multiply(a, b, t: Matmul) -> np.ndarray:
    """The product with `t.stages` copies in flight: depth one is the plain loop, deeper rings run `gemm`."""
    return (gemm_plain if t.stages == 1 else gemm)(t, a, b).numpy()


@kernel
def gemm_warp_specialized(t: Matmul, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk, stages=t.stages, schedule=WarpSpecialized(producers=1, consumers=2)):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    tiny_a = np.array([[1, 2], [3, 4]], np.float32)
    tiny_b = np.array([[2, 1], [1, 2]], np.float32)
    asynchronous = device.target.has(Feature.ASYNC_COPY)
    depths = (2, 3) if asynchronous else (1, 2)  # a depth above two needs asynchronous copies
    for stages in depths:  # three stages over two K tiles: the pipeline is deeper than the loop
        c = multiply(tiny_a, tiny_b, Matmul(bm=2, bn=2, bk=1, stages=stages))
        np.testing.assert_array_equal(c, [[4, 5], [10, 11]])
        log.info("%s stages %d over 2 K tiles: [[4, 5], [10, 11]] as expected", level, stages)

    rng = np.random.default_rng(0)
    m, n, k = 50, 38, 70  # none a multiple of a tile: the ragged edges are part of the product
    a_host = rng.standard_normal((m, k)).astype(np.float32)
    b_host = rng.standard_normal((k, n)).astype(np.float32)
    want = a_host.astype(np.float64) @ b_host.astype(np.float64)
    tolerance = 70 * np.finfo(np.float32).eps * np.abs(want).max()
    for stages in depths:
        c = multiply(a_host, b_host, Matmul(bm=16, bn=16, bk=8, stages=stages))
        error = np.abs(c - want).max()
        assert error <= tolerance, (stages, error, tolerance)
        log.info("%s stages %d, %dx%dx%d: max abs error %.2e <= %.2e", level, stages, m, n, k, error, tolerance)
    if not asynchronous:
        try:
            gemm(Matmul(bm=16, bn=16, bk=8, stages=3), a_host, b_host)
        except TargetError as error:
            assert "ASYNC_COPY" in str(error), str(error)
            log.info("%s explicit stages 3 refused by name: %s", level, str(error).splitlines()[0])
        else:
            raise AssertionError("expected TargetError for stages=3 without ASYNC_COPY")

    try:
        gemm_warp_specialized(Matmul(bm=2, bn=2, bk=1, stages=3), tiny_a, tiny_b)
    except TargetError as error:
        assert "WarpSpecialized" in str(error), str(error)
        log.info("%s explicit WarpSpecialized refused before launch: %s", level, str(error).splitlines()[0])
    else:
        raise AssertionError("expected TargetError for WarpSpecialized")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
