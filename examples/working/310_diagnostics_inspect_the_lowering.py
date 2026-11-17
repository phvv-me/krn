"""Inspectable lowering: the typed IR of a kernel as text, and the device text the card compiles, from one inspection

`inspect_kernel` returns the artifacts it is asked for as attributes: `ir` marks the source line of every statement,
and `source` is the device text that `emit` returns for the same target, NVVM on NVIDIA and AIR on Apple. Both come
from the card's own target, and the card then runs the kernel that this text describes, so the output is checked
against NumPy: the text that is inspected is the text that runs.

Milestone: 4
Topics: lowering, IR, inspection, device text
Needs: 305_diagnostics_read_compile_errors
"""

import logging

import numpy as np

import krn
from krn import Items, Vector, debug, grid, kernel
from krn import types as T
from krn.debug import capture, emit, inspect_kernel

log = logging.getLogger("310_diagnostics_inspect_the_lowering")


@kernel
def scale_and_shift(a: T.f32, x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = a * x[i] + 1.0


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    target = device.target
    kernel_ir = capture(scale_and_shift, target=target)
    inspection = inspect_kernel(kernel_ir, target, artifacts=frozenset({debug.Artifact.IR, debug.Artifact.SOURCE}))

    log.info("1. the typed IR, one node per line, with the source line of each statement")
    log.info("%s", inspection.ir)
    marks = inspection.ir.count("(line ")
    assert marks > 0, inspection.ir
    log.info("   %d statements carry their source line", marks)

    log.info(
        "2. the device text the backend compiles (NVVM on NVIDIA, AIR on Apple, LLVM IR on the CPU), "
        "the same text emit returns"
    )
    assert inspection.source == emit(kernel_ir, target)
    markers = {"apple": "!air.kernel", "cpu": "define void @scale_and_shift("}
    kernel_marker = markers.get(target.vendor, "define ptx_kernel")
    assert inspection.source.startswith("target ") and kernel_marker in inspection.source, inspection.source[:400]
    log.info("   %d lines of device text", inspection.source.count("\n"))

    n = 1000
    rng = np.random.default_rng(10)
    x_host = rng.standard_normal(n).astype(np.float32)
    y = np.zeros_like(x_host)
    scale_and_shift[device](2.0, x_host, y, launch=Items(n))
    np.testing.assert_allclose(y, np.float32(2.0) * x_host + 1.0, rtol=1e-6)
    log.info("%s the inspected kernel runs on the card: %d items agree with numpy", level, n)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
