import numpy as np

import krn
from krn import Kernel, T, Vector, items, kernel
from tests.bench.common.py.block_operands import measure, place_inputs


@kernel
def apply_fp32[E: T.fp](x: Vector[E], out: Vector[T.f32], fn: Kernel) -> None:
    for i in items(x):
        out[i] = fn(x[i].to(T.f32))


def ulp_error(got: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """Error in float32 spacings at the reference. Equal infinities agree, and a NaN fails."""
    _, exponent = np.frexp(np.abs(exact))
    spacing = np.ldexp(1.0, np.where(exact == 0, -149, np.maximum(exponent - 24, -149)))
    with np.errstate(invalid="ignore"):
        error = np.abs(got.astype(np.float64) - exact) / spacing
    return np.where(got == exact, 0.0, np.where(np.isnan(error), np.inf, error))


def check_accuracy(data, bench, device, fn, reference, bounds, margin=0.0):
    (source,), unpack = place_inputs(data, device)
    out = krn.empty(source.shape, dtype=T.f32, device=device)
    measure(bench, unpack, apply_fp32, source, out, fn)
    result = out.numpy()
    if (bound := bounds.get(device.target.vendor)) is not None:
        worst = ulp_error(result, reference(data.inputs[0])).max(initial=0.0)
        assert worst <= bound + margin, (device.target.arch, worst, bound)
    data.check(result)
