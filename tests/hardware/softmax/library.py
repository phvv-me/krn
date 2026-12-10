"""`la.softmax`, `la.log_softmax` and a layer norm on the GPU: the least device time of 20 calls (CUPTI kernel
records, each call's kernels summed) and the most registers a thread, each result saved for a bit comparison with
another tree's.

argv: the folder for the results, then ROWSxCOLS shapes, each with an optional `:bf16` or `:f16`."""

import logging
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import ml_dtypes
import numpy as np

import krn
from krn import la, math
from krn.profile.providers.nv.bindings import cupti

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("probe")
launches: list[tuple[str, int, int]] = []
FUNCTIONS: dict[str, Callable[[krn.Tensor], krn.Tensor]] = {
    "softmax": la.softmax,
    "log_softmax": la.log_softmax,
    "layer_norm": partial(la.normalize, center=math.mean, scale=partial(math.rms, eps=1e-5)),
}
TYPES = {"": np.float32, "f16": np.float16, "bf16": ml_dtypes.bfloat16}


def requested() -> tuple[int, int]:
    return 8 * 1024 * 1024, 0


def completed(activities) -> None:
    launches.extend(
        (a.name, a.end - a.start, a.registers_per_thread)
        for a in activities
        if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL
    )


def least(function: Callable[[krn.Tensor], krn.Tensor], x: krn.Tensor) -> tuple[float, int]:
    """The least microseconds a call of 20, each kernel at its least, and the most registers a thread."""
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
folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
gpu = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(3)
for spec in sys.argv[2:]:
    shape_text, _, kind = spec.partition(":")
    rows, cols = map(int, shape_text.split("x"))
    x = krn.tensor((rng.standard_normal((rows, cols)) * 8.0).astype(np.float32).astype(TYPES[kind]), device=gpu)
    for title, function in FUNCTIONS.items():
        name = f"{title}-{shape_text}-{kind or 'f32'}"
        np.save(folder / f"{name}.npy", function(x).numpy())
        log.info("%s: %.1f us least, %d registers", name, *least(function, x))
