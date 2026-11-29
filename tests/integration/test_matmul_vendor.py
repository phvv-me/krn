import numpy as np
import pytest

import krn
from krn import Lib, T, configure, lib

M, K, N = 96, 80, 64
TOLERANCE = {np.float32: 1e-4, np.float16: 5e-2}


@pytest.mark.hardware
def test_the_vendor_product_multiplies_dense_strided_and_transposed_operands_on_every_device_that_has_one() -> None:
    rng = np.random.default_rng(20261129)
    for device in krn.devices():
        if not device.target.libraries & {"mps", "cublaslt"}:
            continue
        for dtype, held in ((np.float32, T.f32), (np.float16, T.f16)):
            a, b = rng.uniform(-1, 1, (M, K)).astype(dtype), rng.uniform(-1, 1, (K, N)).astype(dtype)
            want = a.astype(np.float64) @ b.astype(np.float64)
            dense = krn.tensor(a, device=device), krn.tensor(b, device=device)
            stored = [krn.tensor(np.ascontiguousarray(x.T), device=device) for x in (a, b)]
            operands = {
                "dense": dense,
                "a held transposed": (stored[0].T, dense[1]),
                "b held transposed": (dense[0], stored[1].T),
                "both held transposed": (stored[0].T, stored[1].T),
            }
            for name, (left, right) in operands.items():
                out = krn.empty((M, N), dtype=held, device=device)
                with configure(lib=Lib(mode="vendor")):
                    lib.matmul(left, right, out=out)
                np.testing.assert_allclose(
                    out.numpy(), want, atol=TOLERANCE[dtype], err_msg=f"{name} at {dtype.__name__} on {device}"
                )
