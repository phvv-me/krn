"""How far krn's half precision convolutions stand from a float32 accumulation of the same inputs, by cuDNN algorithm.

Boards 9 to 12 failed two GPU cells on the GH200 at batch 100 by the folder's tolerance: L1_056's conv2d in float16
(max abs error 0.0315 at rtol 0.001, atol 1e-4) and L1_058's transposed conv3d in bfloat16 (0.25 at rtol 2**-7),
while batch 1, 10 and 1,000 pass. The largest error is a rounding of half an ulp at an output near 32 or 64 and is
inside the tolerance; the outputs outside it are sums that cancel to nearly zero, where the tolerance is its
absolute part alone. This runs one problem's shapes in one half type and again with the same values held in
float32, and reports the outputs outside the folder's tolerance (1e-4 and the larger of 1e-3 and one spacing of the
type), the largest error, the largest error among the outputs under 1/16 (the accumulation's own error, since a
rounding there is under 2e-5), and the largest distance in ulps of the half type (an output under 1 counts the ulp
at 1); `krn.lib.general` logs the body each call took and the candidates' times. On an NVIDIA device it then names
the algorithm and math type cuDNN's plan chose, and runs the plan again under every algorithm and math type cuDNN
accepts for the shape, timing each over three calls, so the report prices the algorithms that stay inside.

argv: the device kind (gpu or cpu), the batch, a word of the problem's name and the half type. Run from a stacked
tree's root with `PYTHONPATH=src:.`."""

import ctypes
import logging
import sys
import time

import ml_dtypes
import numpy as np

import krn
from krn import types as T
from krn.lang.nv import cudnn
from krn.lib.convolution import Conv

logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s")
logging.getLogger("krn.lib.general").setLevel(logging.INFO)
log = logging.getLogger("conv-half-ulps")
log.setLevel(logging.INFO)
PROBLEMS = {  # x and w shapes after the batch, as tests/bench/L1_convolution/common.toml states them, and transposed
    "L1_056 conv2d": ((64, 512, 256), (128, 64, 5, 7), False),
    "L1_058 conv_transpose3d": ((32, 16, 32, 64), (32, 16, 3, 5, 7), True),
}
HALVES = {"float16": (np.dtype(np.float16), 10), "bfloat16": (np.dtype(ml_dtypes.bfloat16), 7)}
ATOL, RTOL = 1e-4, 1e-3
SMALL = 1 / 16
CALLS = 3
FORWARD = ("implicit_gemm", "implicit_precomp_gemm", "gemm", "direct", "fft", "fft_tiling", "winograd", "nonfused")
BACKWARD_DATA = ("algo_0", "algo_1", "fft", "fft_tiling", "winograd", "nonfused")
MATHS = {0: "default", 1: "tensor_op", 2: "tensor_op_allow_conversion", 3: "fma"}


def distance(narrow: np.ndarray, wide: np.ndarray, fraction_bits: int) -> str:
    """The outputs of `narrow` outside the tolerance of `wide`, and its largest errors: any, near zero, in ulps."""
    outside, furthest, near_zero, ulps = 0, 0.0, 0.0, 0.0
    for image in range(wide.shape[0]):
        magnitude = np.abs(wide[image])
        gap = np.abs(narrow[image].astype(np.float32) - wide[image])
        outside += int((gap > ATOL + max(RTOL, 2.0**-fraction_bits) * magnitude).sum())
        furthest = max(furthest, float(gap.max()))
        near_zero = max(near_zero, float(gap.max(where=magnitude < SMALL, initial=0.0)))
        ulp = np.ldexp(np.float32(1), np.frexp(np.maximum(magnitude, 1))[1] - 1 - fraction_bits)
        ulps = max(ulps, float((gap / ulp).max()))
    return (
        f"{outside} of {wide.size} outside, largest error {furthest:.3g}, {near_zero:.3g} under 1/16, {ulps:.2f} ulps"
    )


def sweep(x: krn.Tensor, w: krn.Tensor, out: krn.Tensor, wide: np.ndarray, fraction_bits: int) -> None:
    """Runs cuDNN's plan of the half call under each algorithm and math type it accepts, timed, with each distance."""
    api, session = cudnn.library(), cudnn._sessions()
    problem = next((key for key in session.plans if key.x == x.shape and key.dtype is not T.f32), None)
    if api is None or problem is None:
        log.info("  no cuDNN plan of the half type was made")
        return
    plan, names = session.plans[problem], BACKWARD_DATA if problem.transposed else FORWARD
    chose = ctypes.c_int()
    api.cudnnGetConvolutionMathType(plan.conv, ctypes.byref(chose))
    log.info("  the plan chose %s under %s math", names[plan.algorithm], MATHS[chose.value])
    if problem.transposed:
        order, measure = (plan.w, plan.x), api.cudnnGetConvolutionBackwardDataWorkspaceSize
    else:
        order, measure = (plan.x, plan.w), api.cudnnGetConvolutionForwardWorkspaceSize
    for math, algorithm in ((math, algorithm) for math in (1, 0, 3) for algorithm in range(len(names))):
        nbytes = ctypes.c_size_t()
        api.cudnnSetConvolutionMathType(plan.conv, math)
        if measure(session.handle, *order, plan.conv, plan.out, algorithm, ctypes.byref(nbytes)):
            continue
        plan.algorithm, plan.workspace = algorithm, nbytes.value
        try:
            cudnn.convolve(x, w, out, problem, x.device.launch_stream())
            report = distance(out.numpy(), wide, fraction_bits)
            start = time.perf_counter()
            for _ in range(CALLS):
                cudnn.convolve(x, w, out, problem, x.device.launch_stream())
            x.device.sync()
            report = f"{(time.perf_counter() - start) / CALLS * 1e3:.2f} ms a call, {report}"
        except (RuntimeError, MemoryError) as error:
            report = f"refused ({error})"
        log.info("  %s under %s, workspace %d MiB: %s", names[algorithm], MATHS[math], nbytes.value >> 20, report)


kind, batch, word, name = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
device = next(each for each in krn.devices() if each.kind == kind)
problem, (x_shape, w_shape, transposed) = next(item for item in PROBLEMS.items() if word in item[0])
half, fraction_bits = HALVES[name]
rng = np.random.default_rng(batch)
conv = Conv(transposed=transposed)
x = (rng.random((batch, *x_shape), dtype=np.float32) * 2 - 1).astype(half)
w = (rng.random(w_shape, dtype=np.float32) * 2 - 1).astype(half)
wide = conv(krn.tensor(x.astype(np.float32), device=device), krn.tensor(w.astype(np.float32), device=device)).numpy()
held = krn.tensor(x, device=device), krn.tensor(w, device=device)
out = conv(*held)
log.info("%s %s batch=%d on %s: %s", problem, name, batch, device, distance(out.numpy(), wide, fraction_bits))
if device.kind == "gpu" and cudnn.takes(held[0]):
    sweep(*held, out, wide, fraction_bits)
