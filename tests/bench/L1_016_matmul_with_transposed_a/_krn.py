"""KernelBench level 1, problem 16 in krn: `A.T @ B` as the plan `lib.plan_matmul` makes of the transposed view of A,
which shares A's storage and copies nothing.

The dispatcher picks the route, as a user's call does: the vendor's library where the device has one (cuBLASLt on an
NVIDIA card, which reads the view by its transpose flag), krn's own kernels elsewhere. The plan holds that choice and
what the route builds on every call, as L1_001's version does, so the timed call runs the product and nothing else.
"""

from kbench import setup

import krn
from krn import lib
from tests.bench.common.py.block_products import check_product


@setup
def check(data, bench, device):
    if data.encoded:
        check_product(data, bench, device, transpose_a=True)
        return
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    data.check(bench(lib.plan_matmul(a.T, b))().numpy())
