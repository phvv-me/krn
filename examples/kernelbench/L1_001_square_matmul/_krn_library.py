"""KernelBench level 1, problem 1 in krn: the square product as the host call `lib.matmul(a, b)` on device tensors.

The dispatcher picks the route, as a user's call does: the vendor's library where the device has one (cuBLASLt on an
NVIDIA card), krn's own kernels elsewhere.
"""

from kbench import setup

import krn
from krn import lib


def matmul(a, b):
    return lib.matmul(a, b)


@setup
def check(data, bench, device):
    a, b = data.inputs
    data.check(bench(matmul)(krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy())
