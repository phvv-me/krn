"""KernelBench level 1, problem 16 in krn: `A.T @ B` as the host call `lib.matmul` on the transposed view of A, which
shares A's storage and copies nothing.

The dispatcher picks the route, as a user's call does: the vendor's library where the device has one (cuBLASLt on an
NVIDIA card, which reads the view by its transpose flag), krn's own kernels elsewhere.
"""

from kbench import setup

import krn
from krn import lib
from tests.bench.common.py.block_products import check_product


def matmul_at_b(a, b):
    return lib.matmul(a.T, b)


@setup
def check(data, bench, device):
    if data.encoded:
        check_product(data, bench, device, transpose_a=True)
        return
    a, b = data.inputs
    data.check(bench(matmul_at_b)(krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy())
