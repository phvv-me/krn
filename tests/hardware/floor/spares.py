"""Where a warm floor call's allocations come from on an NVIDIA device: after `WARM` calls, over `CALLS` more, the spare
buffers it took and the driver pool's allocations a call, the spares kept by size, and each distinct allocation stack.
argv: the device kind (gpu)."""

import logging
import sys
import traceback
from collections import Counter
from functools import partial

import numpy as np

import krn
from krn import la, lib
from krn.runtime.cuda_backend import CUDAStream, NativeBuffer

logging.basicConfig(level=logging.INFO, format="%(message)s")
WARM = CALLS = 3000
rng = np.random.default_rng(0)
device = next(each for each in krn.devices() if each.kind == sys.argv[1])
pooled, spare = device._pooled, device._spare
counts, stacks = Counter(), Counter()


def tensor(*shape: int) -> krn.Tensor:
    return krn.tensor(rng.uniform(-1, 1, shape).astype(np.float32), device=device)


def counted_pooled(nbytes: int, stream: CUDAStream) -> NativeBuffer:
    counts["pooled"] += 1
    return pooled(nbytes, stream)


def counted_spare(nbytes: int, stream: CUDAStream) -> NativeBuffer:
    counts["spare"] += 1
    frames = traceback.extract_stack(limit=8)[:-1]
    stacks[" <- ".join(f"{f.name}@{f.filename.rsplit('/krn/', 1)[-1]}:{f.lineno}" for f in reversed(frames))] += 1
    return spare(nbytes, stream)


one, rows, left, column = tensor(1), tensor(4, 8), tensor(4, 4), tensor(4, 1)
for label, call in (
    ("softmax 4x8", partial(la.softmax, rows)),
    ("matvec 4x4 @ 4x1", partial(lib.matmul, left, column)),
    ("sum 4x8", partial(rows.sum, axis=1)),
    ("cumsum 1", partial(one.cumsum, axis=0)),
):
    device._pooled, device._spare = pooled, spare
    for _ in range(WARM):
        call()
    device.sync()
    counts.clear()
    stacks.clear()
    device._pooled, device._spare = counted_pooled, counted_spare
    for _ in range(CALLS):
        call()
    device.sync()
    kept = {size: len(buffers) for size, buffers in device._spares.items()}
    logging.info("%s: %s a call; spares by size %s", label, {k: round(v / CALLS, 3) for k, v in counts.items()}, kept)
    for stack, count in stacks.most_common(3):
        logging.info("- %.3f a call: %s", count / CALLS, stack)
device._pooled, device._spare = pooled, spare
