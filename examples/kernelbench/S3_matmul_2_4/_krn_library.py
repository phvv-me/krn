"""KernelBench-style 2:4 structured sparse product in krn, the library route: A is pruned to 2:4 once, before the timed
call, and the timed call is the host call `nm_matmul`, krn's prebuilt product on the sparse tensor cores (`mma.sp`),
with f32 accumulators and an f32 result. The folder writes no kernel. On a device below sm_80 krn refuses the product by
name (TargetError, asserted here), and the row is unsupported, never a pass.
"""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn.errors import TargetError
from krn.lang.nv import nm_matmul
from krn.linalg.sparse import N2M4, NM


@setup
def check(data, bench, device):
    a, b = (krn.tensor(array.astype(np.float16), device=device) for array in data.inputs)
    a24 = NM.prune(a, N2M4)
    if device.target.vendor != "nv":
        try:
            nm_matmul(a24, b)
        except TargetError as error:
            raise NamedRefusal(f"unsupported on {device.target.arch}: krn refuses the 2:4 product: {error}") from error
        raise AssertionError(f"the 2:4 product ran on {device}, which has no sparse tensor cores")
    data.check(bench(nm_matmul)(a24, b).numpy())
