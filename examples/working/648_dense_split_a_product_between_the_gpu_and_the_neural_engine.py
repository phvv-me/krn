"""A float16 product split between the GPU and the Neural Engine, which a call asks for by name

`la.matmul(a, b)` takes the fastest route that keeps the precision of the types, and `la.explain_matmul(a, b)` names it.
A call can also pin a float16 product to the Neural Engine, the matrix accelerator beside an Apple GPU: it reads the
tensors' pages in place through an IOSurface that wraps them and takes the first rows of the output, while MPS takes the
rest at the same time, and both finish together. The share of the rows comes from the two rates
(`krn.lang.apple.npu.matmul`): 0.61 at 2048 cubed on an M4 Pro, where the pair runs 2.3 times as fast as MPS, and 0.13
on an M5 Ultra, whose GPU has matrix units of its own. The engine rounds the products of small entries away, so no call
takes it unasked. The example runs the product at three sizes, checks each against NumPy within the float16 rounding of
its result, and where the device has an engine checks that the engine and MPS agree and that a float32 product pinned to
it is refused.

Milestone: 6
Topics: vendor libraries, dispatch, la.matmul, explain, neural engine, split dispatch
Needs: 620_dense_call_the_vendor_matmul_when_faster
"""

import logging

import numpy as np

import krn
from krn import Dispatch, configure, la
from krn.ops.candidates import NoCandidate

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
        a, b = krn.tensor(a_host), krn.tensor(b_host)
        out = la.matmul(a, b)
        error = error_of(out.numpy(), want)
        assert error < 2e-3, (m, k, n, error)
        log.info(
            "%s %dx%dx%d on %s: largest error %.2e of the largest entry",
            level,
            m,
            k,
            n,
            la.explain_matmul(a, b).algorithm,
            error,
        )

    if "npu" not in device.target.libraries:
        return
    a_host, b_host = (
        rng.uniform(-1, 1, (2048, 2048)).astype(np.float16),
        rng.uniform(-1, 1, (2048, 2048)).astype(np.float16),
    )
    a, b = krn.tensor(a_host), krn.tensor(b_host)
    results = {}
    for route in ("npu", "mps"):
        with configure(dispatch=Dispatch(mode=route)):
            assert la.explain_matmul(a, b).algorithm == route
            results[route] = la.matmul(a, b).numpy().astype(np.float64)
    gap = error_of(results["npu"], results["mps"])
    assert gap < 2e-3, gap
    log.info("%s 2048 cubed: the engine and MPS differ by %.2e of the largest entry", level, gap)

    wide = krn.tensor(a_host.astype(np.float32)), krn.tensor(b_host.astype(np.float32))
    try:
        with configure(dispatch=Dispatch(mode="npu")):
            la.matmul(*wide)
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
