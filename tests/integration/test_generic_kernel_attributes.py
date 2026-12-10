import numpy as np

import krn
from krn import Feature, Items, Vector, items, kernel, math
from krn.types import fp


@kernel
def sinpi_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x):
        out[i] = math.sinpi(x[i])


def test_a_generic_vector_kernel_matches_numpy_on_every_device() -> None:
    rng = np.random.default_rng(1102)
    for device in krn.devices():
        with device:
            dtypes = (np.float32, np.float64) if Feature.FLOAT64 in device.target.features else (np.float32,)
            for dtype in dtypes:
                x = rng.uniform(-4.0, 4.0, 512).astype(dtype)
                out = np.zeros_like(x)
                sinpi_each(x, out, launch=Items(x.size))
                want = np.sin(np.pi * x.astype(np.float64))
                tolerance = 1e-6 if dtype is np.float32 else 1e-12
                assert float(np.max(np.abs(out.astype(np.float64) - want))) <= tolerance, (device, dtype)
