"""Gather embeddings from a host table using a bounded device working set.

The CPU picks the distinct rows of each batch and uploads them once. The kernel expands those rows back into request
order, including duplicates. The default table is 1 MiB. On an allocated NVIDIA device, --larger-than-hbm initializes
a resident host table larger than the visible GPU memory. Both runs check every output against NumPy indexing.

Milestone: 2
Topics: embeddings, CPU and GPU cooperation, memory placement
Needs: 825_launch_create_tensors_like_torch
"""

import logging
import os
import sys
from time import perf_counter

import numpy as np
import psutil

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T
from krn.facts.targets import NV

log = logging.getLogger(__name__)


@kernel
def expand(rows: Matrix[T.f32], indices: Vector[T.i64], out: Matrix[T.f32]) -> None:
    for i, j in items(out):
        out[i, j] = rows[indices[i], j]


def main(*, larger_than_hbm: bool = False) -> None:
    process = psutil.Process()

    row_bytes = 32 * np.dtype(np.float32).itemsize
    rows = 8192
    if larger_than_hbm:
        gpu = next((device for device in krn.devices() if isinstance(device.target, NV)), None)
        if gpu is None or not (hbm := gpu.adapter.memory.total):
            raise ValueError("the large case needs an NVIDIA device with a measured memory capacity")
        rows = (hbm + (512 << 20)) // row_bytes + 1
        host_available = psutil.virtual_memory().available
        if budget := os.environ.get("MB_JOB_MEMORY_BYTES"):
            host_available = min(host_available, int(budget) - process.memory_info().rss)
        if rows * row_bytes + (768 << 20) > host_available:
            raise MemoryError(f"table and runtime reserve exceed available host bytes {host_available}")
        log.info(
            "visible GPU %s, HBM %d bytes, job budget %s, host available %d bytes",
            gpu.adapter.name,
            hbm,
            budget,
            host_available,
        )
    rng = np.random.default_rng(725)
    rss_before = process.memory_info().rss
    table = np.empty((rows, 32), dtype=np.float32)
    rng.standard_normal(table.shape, dtype=np.float32, out=table)
    log.info(
        "host table %d bytes, process RSS before %d and after %d bytes",
        table.nbytes,
        rss_before,
        process.memory_info().rss,
    )
    requests = np.array([rows - 1, 3, 3, 0, rows // 2 + 1, 1, 0, rows // 2 + 1, 3], dtype=np.int64)
    batch_size = 4
    if larger_than_hbm:
        batch_size = 256
        requests = rng.integers(rows, size=4097, dtype=np.int64)
        requests[0], requests[-1] = 0, rows - 1
        requests[1::4] = requests[:-1:4]
    for device in krn.devices():
        with device:
            start_time = perf_counter()
            staged = 0
            peak_payload = 0
            for start in range(0, requests.size, batch_size):
                batch = requests[start : start + batch_size]
                unique, inverse = np.unique(batch, return_inverse=True)
                selected = krn.tensor(table[unique])
                staged += unique.size * row_bytes
                peak_payload = max(peak_payload, (unique.size + batch.size) * row_bytes + batch.size * 8)
                out = krn.empty((batch.size, table.shape[1]), dtype=T.f32)
                expand(selected, krn.tensor(inverse.astype(np.int64, copy=False)), out)
                np.testing.assert_array_equal(out.numpy(), table[batch])
        log.info(
            "[device %s] %d lookups verified, %d embedding bytes staged, largest batch tensors %d bytes, "
            "%.3f s including validation",
            device.target.arch,
            requests.size,
            staged,
            peak_payload,
            perf_counter() - start_time,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if sys.argv[1:] not in ([], ["--larger-than-hbm"]):
        raise SystemExit("expected zero arguments or --larger-than-hbm")
    main(larger_than_hbm=bool(sys.argv[1:]))
