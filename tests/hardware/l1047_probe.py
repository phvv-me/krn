"""Time krn's L1_047 kernel, a sum over the middle axis, on the GPU with the disk cache off.

Each result is checked against NumPy's float64 sum, and each shape logs the least device time of 20 launches (CUPTI
kernel records) with the kernel's grid, block and registers (anatomy.md, cause 10).

argv: the shapes, as BATCHxDIM1xDIM2, each with an optional `:bf16`.
"""

import logging
import sys

import ml_dtypes
import numpy as np

import krn
from krn import Matrix, T, Tensor, items, kernel
from krn.profile.providers.nv.bindings import cupti

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("probe")
launches: list[tuple[str, int, str]] = []


def requested() -> tuple[int, int]:
    return 8 * 1024 * 1024, 0


def completed(activities) -> None:
    launches.extend(
        (a.name, a.end - a.start, f"{a.grid_x}x{a.grid_y} of {a.block_x}, {a.registers_per_thread} registers")
        for a in activities
        if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL
    )


cupti.activity_register_callbacks(requested, completed)
cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)

krn.configure(**{"cache.disk": False})
device = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(7)


@kernel
def sum_over_dim1[E: T.fp](x: Tensor[E, T.L[3]], y: Matrix[E]) -> None:
    for b, j in items(y):
        y[b, j] = x[b, :, j].to(T.f32).sum().to(y.dtype)


for spec in sys.argv[1:]:
    shape_text, _, kind = spec.partition(":")
    batch, dim1, dim2 = map(int, shape_text.split("x"))
    values = rng.standard_normal((batch, dim1, dim2)).astype(np.float32)
    x = krn.tensor(values.astype(ml_dtypes.bfloat16) if kind == "bf16" else values, device=device)
    y = krn.empty((batch, dim2), dtype=x.dtype, device=device)
    sum_over_dim1(x, y)
    reference = x.numpy().astype(np.float64).sum(axis=1)
    error = float(np.abs(y.numpy().astype(np.float64) - reference).max() / np.abs(reference).max())
    cupti.activity_flush_all(1)
    launches.clear()
    for _ in range(20):
        sum_over_dim1(x, y)
    y.numpy()
    cupti.activity_flush_all(1)
    least = min(ns for name, ns, _ in launches if "sum_over_dim1" in name)
    grid = next(text for name, _, text in launches if "sum_over_dim1" in name)
    log.info(
        "%s %s: %.1f us least of %d, %s, relative error %.2e",
        shape_text,
        kind or "f32",
        least / 1e3,
        len(launches),
        grid,
        error,
    )
