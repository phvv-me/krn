"""Generic top-level kernels over Vector[F] compile and agree with NumPy on every device `krn.devices()` lists.

A generic kernel's pointer parameters carry the LLVM attributes of the entry signature (noalias for the written output,
readonly for the input), and the AIR function type that Metal reads must keep the plain types. This runs the generic
form in float32 everywhere and in float64 where the device has it, and checks each output against NumPy's sin(pi x)."""

import numpy as np

import krn
from krn import Items, Vector, items, kernel, math
from krn.facts.targets import Feature
from krn.types.numbers.floating import fp


@kernel
def sinpi_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sinpi(x[i])


def test_a_generic_vector_kernel_matches_numpy_on_every_device() -> None:
    rng = np.random.default_rng(1102)
    for device in krn.devices():
        dtypes = (np.float32, np.float64) if Feature.FLOAT64 in device.target.features else (np.float32,)
        for dtype in dtypes:
            x = rng.uniform(-4.0, 4.0, 512).astype(dtype)
            out = np.zeros_like(x)
            sinpi_each[device](x, out, launch=Items(x.size))
            want = np.sin(np.pi * x.astype(np.float64))
            tolerance = 1e-6 if dtype is np.float32 else 1e-12
            assert float(np.max(np.abs(out.astype(np.float64) - want))) <= tolerance, (device, dtype)
