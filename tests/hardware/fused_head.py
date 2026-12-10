"""A fused product and log-sum-exp for one token of the linear cross entropy folder: a block takes `rows` classifier
rows as a tile, multiplies them by the embedding and keeps their maximum and sum of exponentials, so the logits never
reach memory. Times it at a few slab heights and block widths against `lib.matmul` into a buffer and the folder's
`peaks` pass, and checks the log-sum-exp against float64. argv: dtype names. Run from a tree's root with
`PYTHONPATH=src:.:tests/bench/linear_cross_entropy:tests/bench/harness/src`."""

import itertools
import logging
import statistics
import sys
import time
from functools import partial

import ml_dtypes
import numpy as np
from _krn import peaks, pieces

import krn
from krn import Blocks, Matrix, T, Tensor, block, cg, kernel, lib, math, warp

logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")
for quiet in ("krn.runtime", "krn.frontend", "krn._internals", "krn.backends", "krn.lang", "krn.lib"):
    logging.getLogger(quiet).setLevel(logging.WARNING)
log = logging.getLogger("fused")
DIM, CLASSES = 2048, 128256
TYPES = {"bfloat16": ml_dtypes.bfloat16, "float16": np.float16, "float32": np.float32}
# (form, classes a block, threads a block, consecutive columns a lane): the tile form's best on a 2g.24gb slice, then
# the warp form over runs of 2 to 16 bytes.
CONFIGS = (
    ("tile", 16, 128, 1),
    *itertools.product(("warps",), (16, 64), (128, 256), (1, 2, 4, 8)),
)


@kernel
def head_peak[E: T.fp](classifier: Matrix[E], embeddings: Matrix[E], parts: Tensor[T.f32, T.L[3]], rows: int) -> None:
    """One token's maximum and sum of exponentials over `rows` classes a block."""
    first = block.index().x * rows
    logits = (classifier[first : first + rows, :].to(T.f32) * embeddings[0, :].to(T.f32)).sum(axis=1)
    peak = logits.max()
    total = math.exp(logits - peak).sum()
    if block.thread_rank() == 0:
        parts[0, block.index().x, 0] = peak
        parts[0, block.index().x, 1] = total


@kernel
def head_warps[E: T.fp](
    classifier: Matrix[E], embeddings: Matrix[E], parts: Tensor[T.f32, T.L[3]], rows: int, lanes: int, run: int
) -> None:
    """One token's maximum and sum of exponentials over `rows` classes a block, a warp a class.

    Each lane reads `run` consecutive columns at a time, and the warp's reduce gives the class's logit."""
    group = cg.this_thread_block()
    team = cg.tiled_partition(group, warp.size())
    first, width, lane = block.index().x * rows, warp.size(), team.thread_rank()
    top, total = -math.inf, 0.0
    for row in range(first + team.meta_group_rank(), min(first + rows, classifier.shape[0]), lanes // width):
        dot = 0.0
        for column in range(lane * run, classifier.shape[1], width * run):
            for sub in range(run):
                dot += classifier[row, column + sub].to(T.f32) * embeddings[0, column + sub].to(T.f32)
        logit = team.reduce(dot, cg.plus)
        higher = max(top, logit)
        total = total * math.exp(top - higher) + math.exp(logit - higher)
        top = higher
    peak = group.reduce(top, cg.greater)
    total = group.reduce(total * math.exp(top - peak) if lane == 0 else 0.0, cg.plus)
    if block.thread_rank() == 0:
        parts[0, block.index().x, 0] = peak
        parts[0, block.index().x, 1] = total


FORMS = {"tile": head_peak, "warps": head_warps}


def product_and_pass(embeddings, classifier, buffer, cut, lanes: int) -> None:
    """The folder's way: the logits through `lib.matmul` into `buffer`, then its `peaks` pass into `cut`."""
    lib.matmul(embeddings, classifier.T, out=buffer)
    peaks(buffer, cut, -(-CLASSES // cut.shape[1]), lanes, launch=Blocks(1, cut.shape[1], threads=lanes))


def steady(call, device) -> float:
    """The median of eleven waited calls after one, in milliseconds."""
    call()
    device.sync()
    times = []
    for _ in range(11):
        start = time.perf_counter()
        call()
        device.sync()
        times.append(time.perf_counter() - start)
    return 1e3 * statistics.median(times)


def main(kinds: list[str]) -> None:
    device = next(d for d in krn.devices() if d.kind == "gpu")
    rng = np.random.default_rng(0)
    for kind in kinds:
        classifier_host = (rng.standard_normal((CLASSES, DIM)) / 64).astype(TYPES[kind])
        embeddings_host = rng.standard_normal((1, DIM)).astype(TYPES[kind])
        logits64 = (embeddings_host.astype(np.float64) @ classifier_host.astype(np.float64).T)[0]
        want = logits64.max() + np.log(np.exp(logits64 - logits64.max()).sum())
        with device:
            classifier, embeddings = krn.tensor(classifier_host), krn.tensor(embeddings_host)
            lanes = device.target.block_lanes(512)
            buffer = krn.empty((1, CLASSES), dtype=classifier.dtype)
            cut = krn.empty((1, pieces(1, CLASSES, lanes), 2), dtype=T.f32)
            split = partial(product_and_pass, embeddings, classifier, buffer, cut, lanes)
            log.info("%s split: product and pass %.4f ms", kind, steady(split, device))
            for form, rows, width, run in CONFIGS:
                blocks, threads = -(-CLASSES // rows), device.target.block_lanes(width)
                parts = krn.empty((1, blocks, 2), dtype=T.f32)
                launch = Blocks(blocks, threads=threads)
                given = (rows,) if form == "tile" else (rows, threads, run)
                call = partial(FORMS[form], classifier, embeddings, parts, *given, launch=launch)
                ms = steady(call, device)
                got = parts.numpy()[0]
                lse = got[:, 0].max() + np.log((got[:, 1] * np.exp(got[:, 0] - got[:, 0].max())).sum())
                rate = classifier_host.nbytes / ms / 1e6
                log.info(
                    "%s %s rows %d threads %d run %d: %.4f ms (%.0f GB/s), lse error %.1e",
                    kind, form, rows, threads, run, ms, rate, abs(lse - want),
                )  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1:])
