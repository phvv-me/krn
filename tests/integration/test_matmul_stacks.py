import numpy as np
import pytest

import krn
from krn import T, lib
from krn.errors import TargetError
from krn.facts.targets import NV

LEAD, M, K, N = (2, 3), 5, 7, 4


@pytest.mark.hardware
def test_a_product_of_stacks_multiplies_matrix_by_matrix_or_is_refused_by_name() -> None:
    rng = np.random.default_rng(20261129)
    a = rng.standard_normal((*LEAD, M, K)).astype(np.float32)
    b = rng.standard_normal((*LEAD, K, N)).astype(np.float32)
    b_held = np.ascontiguousarray(b.swapaxes(-1, -2))
    a_held = np.ascontiguousarray(a.swapaxes(-1, -2))
    want = a.astype(np.float64) @ b.astype(np.float64)
    for device in krn.devices():
        da, db = krn.tensor(a, device=device), krn.tensor(b, device=device)
        if not isinstance(device.target, NV):
            with pytest.raises(TargetError, match="a product of f32 and f32 stacks"):
                lib.matmul(da, db)
            continue
        swapped = (0, 1, 3, 2)
        operands = {
            "dense": (da, db),
            "b held transposed": (da, krn.tensor(b_held, device=device).transpose(*swapped)),
            "a held transposed": (krn.tensor(a_held, device=device).transpose(*swapped), db),
        }
        for name, (left, right) in operands.items():
            out = krn.empty((*LEAD, M, N), dtype=T.f32, device=device)
            assert lib.matmul(left, right, out=out) is out
            np.testing.assert_allclose(out.numpy(), want, rtol=1e-5, atol=1e-5, err_msg=f"{name} on {device}")
        np.testing.assert_allclose(lib.matmul(da, db).numpy(), want, rtol=1e-5, atol=1e-5, err_msg=f"new on {device}")
        with pytest.raises(ValueError, match="the same leading axes"):
            lib.matmul(da, krn.tensor(b[0], device=device))
