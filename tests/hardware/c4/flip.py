"""C4's exchange as a flip of the row pairs through global memory, in the forms a krn version could take, on the GPU.

Each form swaps the two rows of 128 integers of every pair and is checked against NumPy; each logs the least device
time of 20 launches (CUPTI kernel records) and its registers (anatomy.md, GH200 second part: the leaders flip with
16-byte accesses and no synchronization). `--keep <folder>` keeps the PTX and SASS.

argv: pair counts, then optionally `--keep` and a folder.
"""

import logging
import sys
from functools import partial

import numpy as np

import krn
from krn import Tensor, Tiles, Vector, block, items, kernel
from krn import types as T
from krn.profile.providers.nv.bindings import cupti

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("flip")
launches: list[tuple[str, int, int]] = []
THREADS = 128
PAIRS = 8


@kernel
def flip_items(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    """Each element from its partner row's, an element a thread."""
    for i in items(out):
        out[i] = x[i ^ THREADS]


@kernel
def flip_tiles(x: Tensor[T.i32, T.L[3]], out: Tensor[T.i32, T.L[3]]) -> None:
    """Each block's pairs as two row tiles: the first row of a pair is written from the second and back."""
    pairs, cols = block.tile(PAIRS, THREADS)
    out[pairs, 0, cols] = x[pairs, 1, cols]
    out[pairs, 1, cols] = x[pairs, 0, cols]


def requested() -> tuple[int, int]:
    return 8 * 1024 * 1024, 0


def completed(activities) -> None:
    launches.extend(
        (a.name, a.end - a.start, a.registers_per_thread)
        for a in activities
        if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL
    )


def timed(name: str, run) -> tuple[float, int]:
    """The least microseconds of 20 launches of `run` and the kernel's registers."""
    cupti.activity_flush_all(1)
    launches.clear()
    for _ in range(20):
        run()
    device.sync()
    cupti.activity_flush_all(1)
    return min((ns / 1e3, count) for kernel_name, ns, count in launches if name in kernel_name)


cupti.activity_register_callbacks(requested, completed)
cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)
counts, _, keep = " ".join(sys.argv[1:]).partition("--keep")
settings: dict[str, bool | list[str] | str] = {"cache.disk": False}
if keep.strip():
    settings |= {"debug.keep": ["ptx", "sass"], "debug.dump_dir": keep.strip()}
krn.configure(**settings)
device = next(each for each in krn.devices() if each.kind == "gpu")
for pairs in map(int, counts.split()):
    words = np.random.default_rng(7).integers(0, 1024, (pairs, 2, THREADS), dtype=np.int32)
    expected = words[:, ::-1].reshape(-1)
    flat = krn.tensor(words.reshape(-1), device=device)
    cube = krn.tensor(words, device=device)
    out = krn.empty(words.size, dtype=T.i32, device=device)
    out3 = krn.empty(words.shape, dtype=T.i32, device=device)
    forms = {
        "flip_items": (partial(flip_items, flat, out), out),
        "flip_tiles": (partial(flip_tiles, cube, out3, launch=Tiles((pairs, THREADS), (PAIRS, THREADS))), out3),
    }
    for name, (run, result) in forms.items():
        run()
        wrong = int(np.count_nonzero(result.numpy().reshape(-1) != expected))
        least, registers = timed(name, run)
        gigabytes = 2 * words.nbytes / least / 1e3
        log.info(
            "%d pairs %s: %.1f us least of 20, %.0f GB/s, %d registers, %d wrong",
            pairs,
            name,
            least,
            gigabytes,
            registers,
            wrong,
        )
