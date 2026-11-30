"""One call that reaches cuBLASLt, hipBLASLt, Metal Performance Shaders or our kernels, whichever ranks first

`lib.matmul(a, b)` is a plain function. On first use `host.System.detect()` identifies the machine, each candidate
says whether it can run the problem, and the survivors are ordered: the user's filter (`krn.configure(lib=...)`), a
measured winner on disk, the static preference per vendor, and a lazy measurement on the eighth call of a key. A
refusal carries its reason and never falls back silently, and `lib.explain_matmul` names the candidate and the
guarantee without enqueuing anything. Plan-time options live in one frozen dataclass whose result-changing fields are
part of every key. On the Apple GPU the preference is the Neural Engine, MPS, MPSGraph and our kernel, and the first
that takes the problem runs it: a large float16 product runs on the Neural Engine beside the GPU's MPS, a bfloat16 one
in MPSGraph, and the fused epilogue, which no library there fuses, in our kernel; on NVIDIA the vendor library goes
first. The example checks the block against NumPy whichever candidate ran, and the second multiply runs under a
REPEATABLE scope, so only its call pays for bit repeatability.

Milestone: 6
Topics: vendor libraries, dispatch, lib.matmul, explain, measured selection
Needs: 600_dense_write_a_tiled_gemm
"""

import logging
import math

import numpy as np

import krn
from krn import Matrix, Reproducibility, T, Vector, configure, host, lib

log = logging.getLogger("620_dense_call_the_vendor_matmul_when_faster")


def feed_forward(x: Matrix[T.f16], w_up: Matrix[T.f16], bias: Vector[T.f16], w_down: Matrix[T.f16]) -> Matrix[T.f16]:
    """Two matmuls with one fused epilogue each: the vendor library where it fuses it, our kernel where it does not.
    The second must repeat bit for bit, so only its call runs under a REPEATABLE scope."""
    hidden = lib.matmul(x, w_up, epilogue=lib.Epilogue.BIAS_GELU, bias=bias)
    with configure(reproducibility=Reproducibility.REPEATABLE):
        return lib.matmul(hidden, w_down)


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.vectorize(math.erf, otypes=[np.float64])(x / np.sqrt(2)))


def main() -> None:
    """Run the block on this machine's device and check it against numpy, whichever candidate the call chose."""
    device = host.Device.current()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    host_arrays = {
        "x": rng.standard_normal((8, 32)) / 4,
        "up": rng.standard_normal((32, 64)) / 4,
        "b": rng.standard_normal(64) / 4,
        "down": rng.standard_normal((64, 32)) / 4,
    }
    x, w_up, bias, w_down = (krn.tensor(host_arrays[name].astype(np.float16), device=device) for name in host_arrays)
    plan = lib.explain_matmul(x, w_up, epilogue=lib.Epilogue.BIAS_GELU)
    log.info("%s lib.matmul plans the first multiply on %s with a %s guarantee", level, plan.algorithm, plan.guarantee)
    y = feed_forward(x, w_up, bias, w_down)
    got = y.numpy().astype(np.float32)

    f32 = {name: array.astype(np.float16).astype(np.float32) for name, array in host_arrays.items()}
    hidden = gelu(f32["x"] @ f32["up"] + f32["b"]).astype(np.float16).astype(np.float32)
    error = float(np.abs(got - hidden @ f32["down"]).max())
    assert error < 5e-3, error
    log.info("%s feed_forward 8x32x64x32: largest error against numpy %.2e <= 5.00e-03", level, error)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
