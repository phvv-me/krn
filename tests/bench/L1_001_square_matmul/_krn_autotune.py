"""KernelBench level 1, problem 1 in krn with a measured schedule: the tiled product over a set of tiles, K steps,
stage counts and block sizes, the fastest one chosen for the shape, the type and the device before the timed call, as
the autotuned Triton and Helion versions choose theirs. The operands multiply in the type they are stored in: the
compiler takes the matrix instruction that multiplies a float of 8 bits or fewer as stored (32 of K deep, so only a
step of 32 or more) where the target has one, and otherwise runs it in float16, which holds each of its values.

The set is the schedules that came first for some card, type and shape in the sweeps of 2026-11-30
(roadmap/05-profiling/product-schedules.md), with the plain loops a device with no asynchronous copy takes: on the M4
Pro the 32 by 32 block for the smallest product and the 64 by 32 block of 64 threads for the rest.
"""

import logging
import time
from dataclasses import replace

from kbench import setup

import krn
from krn import Matrix, T, Tiles, block, kernel, pipelined, zeros
from krn.errors import CaptureError

logger = logging.getLogger(__name__)
SCHEDULES = (
    (32, 32, 32, 1, 128),
    (64, 32, 16, 1, 64),
    (64, 64, 16, 1, None),
    (64, 128, 16, 1, 128),
    (128, 128, 16, 1, 256),
    (128, 128, 32, 1, 256),
    (64, 64, 16, 4, 256),
    (64, 128, 16, 2, 128),
    (128, 128, 32, 2, 128),
    (128, 128, 32, 3, 128),
    (128, 64, 32, 2, 128),
    (128, 128, 16, 4, 128),
    (64, 128, 32, 2, 512),
)


@kernel
def matmul[E: T.fp, D: T.fp](
    a: Matrix[E], b: Matrix[E], out: Matrix[D], rows_of: int, cols_of: int, step: int, stages: int
):
    rows, cols = block.tile(rows_of, cols_of)
    total = zeros(rows_of, cols_of)
    for ks in pipelined(a.shape[1], step, stages=stages):
        total += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = total


def _launch(shape, schedule):
    tiles = Tiles(shape, schedule[:2])
    return tiles if schedule[4] is None else replace(tiles.blocks, threads=schedule[4])


def _fastest(a, b, out, device):
    """The schedule of SCHEDULES whose product of these operands takes the least time, each compiled by one call and
    timed over three; a schedule the device refuses (stages with no asynchronous copy, tiles past its shared memory)
    is left out."""
    times = {}
    for schedule in SCHEDULES:
        try:
            matmul[device](a, b, out, *schedule[:4], launch=_launch(out.shape, schedule))
        except CaptureError as refusal:
            logger.info(f"{schedule} left out on {device.target.arch}: {' '.join(str(refusal).split())[:160]}")
            continue
        device.sync()
        start = time.perf_counter()
        for _ in range(3):
            matmul[device](a, b, out, *schedule[:4], launch=_launch(out.shape, schedule))
        device.sync()
        times[schedule] = (time.perf_counter() - start) / 3
    best = min(times, key=times.__getitem__)
    logger.info(f"{device.target.arch} {a.dtype} {a.shape} @ {b.shape}: {best} of {len(times)} schedules")
    return best


def _output_type(x, dtype):
    """f32 for an input under 2 bytes, since a sum of products below 16 bits does not fit its type; else `dtype`."""
    return T.f32 if x.dtype.itemsize < 2 else dtype


@setup
def check(data, bench, device):
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    out = krn.empty((a.shape[0], b.shape[1]), dtype=_output_type(data.inputs[0], a.dtype), device=device)
    schedule = _fastest(a, b, out, device)
    bench(matmul)(a, b, out, *schedule[:4], launch=_launch(out.shape, schedule))
    data.check(out.numpy())
