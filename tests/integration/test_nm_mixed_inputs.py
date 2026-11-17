"""The mixed-inputs row of the 2:4 product on every device `krn.devices()` lists. A sparse operand and a dense one must
share their dtype, so a float16 `NM` by a float32 dense matrix is refused by name, listing both dtypes. On a target with
the sparse tensor cores that check is the one that fires; on any other target the named refusal for the missing `mma.sp`
fires first. The dense-by-NM product itself is in test_nm_sparse_tensor_cores.py, which runs on silo."""

import numpy as np
import pytest

import krn
from krn.errors import TargetError
from krn.facts.targets import NV
from krn.lang.nv import nm_matmul
from krn.linalg.sparse import N2M4, NM

M, K, N = 16, 32, 8


def test_a_sparse_product_of_unlike_dtypes_is_refused_by_name_on_every_device() -> None:
    values = np.random.default_rng(7).standard_normal((M, K)).astype(np.float16)
    for device in krn.devices():
        a = NM.prune(krn.tensor(values, device=device), N2M4)
        b = krn.tensor(np.ones((K, N), np.float32), device=device)
        if isinstance(device.target, NV):
            with pytest.raises(ValueError, match=r"one dtype, got float16 and float32"):
                nm_matmul(a, b)
        else:
            with pytest.raises(TargetError, match=r"mma\.sp"):
                nm_matmul(a, b)
