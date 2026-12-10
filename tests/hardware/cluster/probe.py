"""Time C4's kernel, two blocks of a cluster swapping their rows through distributed shared memory, on the GPU.

Each result is checked against the swapped rows, and each block count logs the least device time of 20 launches (CUPTI
kernel records) with the kernel's registers (anatomy.md, GH200 second part). `--keep <folder>` keeps its PTX and SASS.

argv: block counts, each even, then optionally `--keep` and a folder.
"""

import logging
import sys

import numpy as np

import krn
from krn import Blocks, T, Vector, cluster, grid, kernel, math, shared_array, thread
from krn.lang.nv import dsmem
from krn.profile.providers.nv.bindings import cupti

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("probe")
launches: list[tuple[str, int, int]] = []
THREADS = 128


@kernel
def exchange_tiles[E: T.fp](x: Vector[E], out: Vector[T.i32]) -> None:
    """C4's kernel: each block takes the row of the other block of its cluster, through its shared memory."""
    tile = shared_array(T.i32, THREADS)
    i = grid.thread_rank()
    lane = thread.index().x
    tile[lane] = math.floor(x[i].to(T.f32)).to(T.i32)
    cluster.sync()
    partner = dsmem.load(tile[lane], (cluster.block_rank() + 1) % cluster.num_blocks())
    cluster.sync()
    out[i] = partner


def requested() -> tuple[int, int]:
    return 8 * 1024 * 1024, 0


def completed(activities) -> None:
    launches.extend(
        (a.name, a.end - a.start, a.registers_per_thread)
        for a in activities
        if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL
    )


cupti.activity_register_callbacks(requested, completed)
cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)
counts, _, keep = " ".join(sys.argv[1:]).partition("--keep")
settings: dict[str, bool | list[str] | str] = {"cache.disk": False}
if keep.strip():
    settings |= {"debug.keep": ["ptx", "sass"], "debug.dump_dir": keep.strip()}
krn.configure(**settings)
device = next(each for each in krn.devices() if each.kind == "gpu")
for blocks in map(int, counts.split()):
    rows = np.random.default_rng(5).uniform(0.0, 1024.0, (blocks, THREADS)).astype(np.float32)
    x = krn.tensor(rows.reshape(-1), device=device)
    out = krn.empty(blocks * THREADS, dtype=T.i32, device=device)
    launch = Blocks(blocks, threads=THREADS, cluster=(2, 1, 1))
    exchange_tiles(x, out, launch=launch)
    expected = np.floor(rows).astype(np.int32).reshape(-1, 2, THREADS)[:, ::-1].reshape(-1)
    wrong = int(np.count_nonzero(out.numpy() != expected))
    cupti.activity_flush_all(1)
    launches.clear()
    for _ in range(20):
        exchange_tiles(x, out, launch=launch)
    out.numpy()
    cupti.activity_flush_all(1)
    least, registers = min((ns, count) for name, ns, count in launches if "exchange_tiles" in name)
    log.info("%d blocks: %.1f us least of 20, %d registers, %d wrong", blocks, least / 1e3, registers, wrong)
