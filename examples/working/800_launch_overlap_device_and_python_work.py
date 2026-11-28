"""Overlapping device work and Python work with async/await: six batches of a GEMM and its GELU, one stream per task

A launch returns at once, and the device is one more thing to await. The current stream is a `ContextVar`, so
`async with device.stream():` gives every task its own in-order queue, and leaving the block awaits that queue. Each
batch runs its GEMM and its bias with GELU on its own stream, and the tasks share one `TaskGroup`, so the batches
overlap while the host runs the others. A timeout bounds the whole group, and a failure in any task cancels the rest and
raises as an exception group. Each batch is checked against NumPy with a relative tolerance of 2**-10 and an absolute
tolerance of 1e-3, the float16 bound of the output's store.

Milestone: 7
Topics: async launches, streams, TaskGroup, timeouts
Needs: 115_language_chain_tile_methods_and_update_in_place
"""

import asyncio
import logging

import numpy as np

import krn
from krn import Const, Matrix, Vector, block, kernel, pipelined, struct, zeros
from krn import types as T

SIGMOID_SCALE = 1.702  # gelu(x) is close to x * sigmoid(1.702 x)

log = logging.getLogger("800_launch_overlap_device_and_python_work")


@struct
class Tiling:
    bm: Const[int] = 64
    bn: Const[int] = 64
    bk: Const[int] = 32


@kernel
def gemm(t: Tiling, a: Matrix[T.f16], b: Matrix[T.f16], c: Matrix[T.f32]) -> None:
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


@kernel
def bias_gelu(t: Tiling, h: Matrix[T.f32], bias: Vector[T.f32], y: Matrix[T.f16]) -> None:
    rows, cols = block.tile(t.bm, t.bn)
    v = h[rows, cols].add(bias[cols])
    y[rows, cols] = v.div(v.mul(-SIGMOID_SCALE).exp().add(1.0))


async def run_batch(
    a: Matrix[T.f16],
    b: Matrix[T.f16],
    h: Matrix[T.f32],
    bias: Vector[T.f32],
    y: Matrix[T.f16],
) -> None:
    """One batch on its own stream. Both launches return at once; leaving the block awaits the stream."""
    t = Tiling()
    async with krn.device().stream():
        gemm[t](a, b, h)
        bias_gelu[t](h, bias, y)


async def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    batches = []
    for _ in range(6):
        a = krn.tensor(rng.standard_normal((70, 96)).astype(np.float16), device=device)
        b = krn.tensor(rng.standard_normal((96, 80)).astype(np.float16), device=device)
        bias = krn.tensor(rng.standard_normal(80).astype(np.float32), device=device)
        batches.append(
            (
                a,
                b,
                krn.empty((70, 80), dtype=T.f32, device=device),
                bias,
                krn.empty((70, 80), dtype=T.f16, device=device),
            )
        )
    async with asyncio.timeout(30), asyncio.TaskGroup() as group:
        for batch in batches:
            group.create_task(run_batch(*batch))
    for a, b, _, bias, y in batches:
        v = a.numpy().astype(np.float32) @ b.numpy().astype(np.float32) + bias.numpy()
        np.testing.assert_allclose(
            y.numpy().astype(np.float32), v / (1 + np.exp(-SIGMOID_SCALE * v)), rtol=2**-10, atol=1e-3
        )
    log.info("%s %d batches on their own streams agree with numpy", level, len(batches))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(main())
