"""Whether the one-token head of the linear cross entropy folder is bound by its loads' width: the folder's `head` reads
four bfloat16 a lane in four 2-byte loads, since krn proves no 8-byte alignment for a thread's scalar reads, and these
forms read the same classifier as 64-bit words, one or two a lane, and unpack each word's four bfloat16 with shifts.
Times each on the first GPU against float64. Run from a tree's root with
`PYTHONPATH=src:.:tests/bench/linear_cross_entropy:tests/bench/harness/src`."""

import logging
import statistics
import time
from functools import partial

import ml_dtypes
import numpy as np
from _krn import head

import krn
from krn import Blocks, Matrix, T, Tensor, block, cg, kernel, math, warp

logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")
for quiet in ("krn.runtime", "krn.frontend", "krn._internals", "krn.backends", "krn.lang", "krn.lib"):
    logging.getLogger(quiet).setLevel(logging.WARNING)
log = logging.getLogger("words")
DIM, CLASSES, ROWS = 2048, 128256, 16


@kernel
def head_words(
    classifier: Matrix[T.u64], embeddings: Matrix[T.f32], parts: Tensor[T.f32, T.L[3]], rows: int, lanes: int, run: int
) -> None:
    """One token's maximum and sum of exponentials over `rows` classes a block, a warp a class, each lane reading
    `run` consecutive 64-bit words of four bfloat16."""
    group = cg.this_thread_block()
    team = cg.tiled_partition(group, warp.size())
    first, width, lane = block.index().x * rows, warp.size(), team.thread_rank()
    top, total = -math.inf, 0.0
    for row in range(first + team.meta_group_rank(), min(first + rows, classifier.shape[0]), lanes // width):
        dot = 0.0
        for column in range(lane * run, classifier.shape[1], width * run):
            for sub in range(run):
                word = classifier[row, column + sub]
                low, high = (word & 0xFFFFFFFF).to(T.u32), (word >> 32).to(T.u32)
                at = 4 * (column + sub)
                dot += math.bitcast(low << 16, T.f32) * embeddings[0, at]
                dot += math.bitcast(low & 0xFFFF0000, T.f32) * embeddings[0, at + 1]
                dot += math.bitcast(high << 16, T.f32) * embeddings[0, at + 2]
                dot += math.bitcast(high & 0xFFFF0000, T.f32) * embeddings[0, at + 3]
        logit = team.reduce(dot, cg.plus)
        higher = max(top, logit)
        total = total * math.exp(top - higher) + math.exp(logit - higher)
        top = higher
    peak = group.reduce(top, cg.greater)
    total = group.reduce(total * math.exp(top - peak) if lane == 0 else 0.0, cg.plus)
    if block.thread_rank() == 0:
        parts[0, block.index().x, 0] = peak
        parts[0, block.index().x, 1] = total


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


def main() -> None:
    device = next(d for d in krn.devices() if d.kind == "gpu")
    rng = np.random.default_rng(0)
    classifier_host = (rng.standard_normal((CLASSES, DIM)) / 64).astype(ml_dtypes.bfloat16)
    embeddings_host = rng.standard_normal((1, DIM)).astype(ml_dtypes.bfloat16)
    logits64 = (embeddings_host.astype(np.float64) @ classifier_host.astype(np.float64).T)[0]
    want = logits64.max() + np.log(np.exp(logits64 - logits64.max()).sum())
    blocks = -(-CLASSES // ROWS)
    with device:
        threads = device.target.block_lanes(128)
        parts = krn.empty((1, blocks, 2), dtype=T.f32)
        launch = Blocks(blocks, threads=threads)
        classifier, embeddings = krn.tensor(classifier_host), krn.tensor(embeddings_host)
        words = krn.tensor(classifier_host.view(np.uint64))
        wide = krn.tensor(embeddings_host.astype(np.float32))
        forms = {
            "head, four 2-byte loads": partial(head, classifier, embeddings, parts, ROWS, threads, 4, launch=launch),
            "words, one 8-byte load": partial(head_words, words, wide, parts, ROWS, threads, 1, launch=launch),
            "words, two 8-byte loads": partial(head_words, words, wide, parts, ROWS, threads, 2, launch=launch),
        }
        for name, call in forms.items():
            ms = steady(call, device)
            got = parts.numpy()[0]
            lse = got[:, 0].max() + np.log((got[:, 1] * np.exp(got[:, 0] - got[:, 0].max())).sum())
            rate = classifier_host.nbytes / ms / 1e6
            log.info("%s: %.4f ms (%.0f GB/s), lse error %.1e", name, ms, rate, abs(lse - want))


if __name__ == "__main__":
    main()
