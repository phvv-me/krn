"""krn's transpose, GELU, softmax, log softmax and layer norm at 10,000 squared on the GPU with every kernel's registers
capped at one count (libNVVM's `maxnreg` annotation, which this process adds beside the block bound the printer
writes): each kernel's least device time of 20 calls (CUPTI) and its registers, in float32 and bfloat16.

ptxas gives a kernel more registers than it keeps live at once (`roadmap/05-profiling/anatomy/sass_pressure.py`): on
GH200 the transpose with its element loops unrolled took 126 for a peak of 86, a block fewer a multiprocessor. One
process a cap, so the curve of time against the cap says whether krn should bound its kernels' registers.

argv: the cap, 0 for none."""

import logging
import sys
from collections.abc import Callable
from functools import partial

import ml_dtypes
import numpy as np

import krn
from krn import Tiles, la, math
from krn._internals.nvvm.module import Module
from krn.profile.providers.nv.bindings import cupti
from tests.bench.GM_07_transpose._krn import transpose
from tests.bench.L1_026_gelu._krn import ACC, TILE, gelu

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("probe")
cap = int(sys.argv[1])
bounds = Module._bounds


def capped(self: Module) -> tuple[list[str], list[str]]:
    named, bodies = bounds(self)
    return named, [f'{body[:-1]}, !"maxnreg", i32 {cap}}}' for body in bodies] if cap else bodies


Module._bounds = capped
launches: list[tuple[str, int, int]] = []


def requested() -> tuple[int, int]:
    return 8 * 1024 * 1024, 0


def completed(activities) -> None:
    launches.extend(
        (a.name, a.end - a.start, a.registers_per_thread)
        for a in activities
        if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL
    )


def transposed(x: krn.Tensor) -> krn.Tensor:
    out = krn.empty((x.shape[1], x.shape[0]), dtype=x.dtype)
    transpose(x, out, launch=Tiles(out.shape, (64, 64)))
    return out


def gelu_of(x: krn.Tensor) -> krn.Tensor:
    out = krn.empty(x.shape, dtype=x.dtype)
    gelu(x, out, ACC, launch=Tiles(out.shape, TILE))
    return out


FUNCTIONS: dict[str, Callable[[krn.Tensor], krn.Tensor]] = {
    "transpose": transposed,
    "gelu": gelu_of,
    "softmax": la.softmax,
    "log_softmax": la.log_softmax,
    "layer_norm": partial(la.normalize, center=math.mean, scale=partial(math.rms, eps=1e-5)),
}


def least(function: Callable[[krn.Tensor], krn.Tensor], x: krn.Tensor) -> tuple[float, int]:
    """The least microseconds a call of 20, each kernel at its least, and the most registers a thread."""
    function(x).numpy()
    cupti.activity_flush_all(1)
    launches.clear()
    for _ in range(20):
        y = function(x)
    y.numpy()
    cupti.activity_flush_all(1)
    fastest: dict[str, int] = {}
    for name, ns, _ in launches:
        fastest[name] = min(ns, fastest.get(name, ns))
    return sum(fastest.values()) / 1e3, max(count for _, _, count in launches)


cupti.activity_register_callbacks(requested, completed)
cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)
krn.configure(**{"cache.disk": False})
gpu = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(3)
with gpu:
    for kind, host in {"f32": np.float32, "bf16": ml_dtypes.bfloat16}.items():
        x = krn.tensor((rng.standard_normal((10000, 10000)) * 8.0).astype(np.float32).astype(host))
        for title, function in FUNCTIONS.items():
            log.info("cap %d %s-%s: %.1f us least, %d registers", cap, title, kind, *least(function, x))
