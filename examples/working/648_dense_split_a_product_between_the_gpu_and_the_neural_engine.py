"""A float16 product on the machine's fastest route, which on an Apple device is the Neural Engine beside the GPU

`lib.matmul(a, b)` takes the fastest route that takes the product, and `lib.explain_matmul(a, b)` names it. On an Apple
GPU a float16 product of dense matrices from 1024 cubed up goes to the Neural Engine, the private matrix accelerator
that multiplies in float16: it reads the tensors' pages in place through an IOSurface that wraps them, takes the first
rows of the output while MPS takes the rest at the same time, and both finish together. The share of the rows is a
model of the two devices (`krn.lang.apple.npu.rows_of`), 0.61 at 2048 cubed. A product too small for a second device
stays on MPS, a bfloat16 one runs as an MPSGraph, and a wider type pinned to the engine is refused by name. The example
runs the product at three sizes, checks each against NumPy within the float16 rounding of its result, and where the
device has an engine checks that the engine and MPS agree and that the pinned float32 product is refused.

Milestone: 6
Topics: vendor libraries, dispatch, lib.matmul, explain, neural engine, split dispatch
Needs: 620_dense_call_the_vendor_matmul_when_faster
"""

import logging

import numpy as np

import krn
from krn import Lib, configure, lib
from krn.lib.candidates import NoCandidate

log = logging.getLogger("648_dense_split_a_product_between_the_gpu_and_the_neural_engine")
SIZES = ((256, 256, 256), (1024, 1024, 1024), (2048, 2048, 2048))


def error_of(got: np.ndarray, want: np.ndarray) -> float:
    """The largest difference of the two products, in the largest entry of the reference."""
    return float(np.abs(got.astype(np.float64) - want).max() / np.abs(want).max())


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    for m, k, n in SIZES:
        a_host, b_host = rng.uniform(-1, 1, (m, k)).astype(np.float16), rng.uniform(-1, 1, (k, n)).astype(np.float16)
        want = a_host.astype(np.float64) @ b_host.astype(np.float64)
        a, b = krn.tensor(a_host, device=device), krn.tensor(b_host, device=device)
        out = lib.matmul(a, b)
        error = error_of(out.numpy(), want)
        assert error < 2e-3, (m, k, n, error)
        log.info(
            "%s %dx%dx%d on %s: largest error %.2e of the largest entry",
            level,
            m,
            k,
            n,
            lib.explain_matmul(a, b).algorithm,
            error,
        )

    if "npu" not in device.target.libraries:
        return
    a_host, b_host = (
        rng.uniform(-1, 1, (2048, 2048)).astype(np.float16),
        rng.uniform(-1, 1, (2048, 2048)).astype(np.float16),
    )
    a, b = krn.tensor(a_host, device=device), krn.tensor(b_host, device=device)
    results = {}
    for route in ("npu", "mps"):
        with configure(lib=Lib(mode=route)):
            assert lib.explain_matmul(a, b).algorithm == route
            results[route] = lib.matmul(a, b).numpy().astype(np.float64)
    gap = error_of(results["npu"], results["mps"])
    assert gap < 2e-3, gap
    log.info("%s 2048 cubed: the engine and MPS differ by %.2e of the largest entry", level, gap)

    wide = krn.tensor(a_host.astype(np.float32), device=device), krn.tensor(b_host.astype(np.float32), device=device)
    try:
        with configure(lib=Lib(mode="npu")):
            lib.matmul(*wide)
    except NoCandidate as refused:
        assert "float16" in str(refused), str(refused)
        log.info(
            "%s a float32 product pinned to the engine is refused by name: %s",
            level,
            str(refused).splitlines()[0][:100],
        )
    else:
        raise AssertionError("expected a refusal of a float32 product on the engine")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
