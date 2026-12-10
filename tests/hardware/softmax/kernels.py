"""Each kernel of one `la.softmax` and one `la.log_softmax` call on the GPU: its launches a call, grid, block, registers
and least device time over 20 calls (CUPTI kernel records). `--keep <folder>` keeps the PTX and SASS.

argv: ROWSxCOLS shapes, then optionally `--keep` and a folder."""

import logging
import sys
from collections import defaultdict

import numpy as np

import krn
from krn import la
from krn.profile.providers.nv.bindings import cupti

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("kernels")
launches: list[tuple[str, int, str]] = []
CALLS = 20


def requested() -> tuple[int, int]:
    return 8 * 1024 * 1024, 0


def completed(activities) -> None:
    launches.extend(
        (
            a.name,
            a.end - a.start,
            f"{a.grid_x}x{a.grid_y}x{a.grid_z} of {a.block_x}x{a.block_y}, {a.registers_per_thread} registers",
        )
        for a in activities
        if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL
    )


cupti.activity_register_callbacks(requested, completed)
cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)
shapes, _, keep = " ".join(sys.argv[1:]).partition("--keep")
settings: dict[str, bool | list[str] | str] = {"cache.disk": False}
if keep.strip():
    settings |= {"debug.keep": ["steps", "ptx", "sass"], "debug.dump_dir": keep.strip()}
krn.configure(**settings)
gpu = next(each for each in krn.devices() if each.kind == "gpu")
for shape in shapes.split():
    rows, cols = map(int, shape.split("x"))
    x = krn.tensor(np.random.default_rng(3).standard_normal((rows, cols)).astype(np.float32), device=gpu)
    for function in (la.softmax, la.log_softmax):
        function(x).numpy()
        cupti.activity_flush_all(1)
        launches.clear()
        for _ in range(CALLS):
            y = function(x)
        y.numpy()
        cupti.activity_flush_all(1)
        kernels: dict[tuple[str, str], list[int]] = defaultdict(list)
        for name, ns, launch in launches:
            kernels[name, launch].append(ns)
        for (name, launch), times in kernels.items():
            log.info(
                "%s %s: %s, %.2f launches a call, %s, %.1f us least",
                shape,
                function.__name__,
                name[:60],
                len(times) / CALLS,
                launch,
                min(times) / 1e3,
            )
