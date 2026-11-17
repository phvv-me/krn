"""Correctness folder M3 (bulk copy, cp.async.bulk) in krn: each block's 256 values come into shared memory through
one bulk copy on an mbarrier, then every thread reads its own element. The result must equal a direct copy, against
common.py.

A bulk copy is cp.async.bulk, a descriptor-free bulk transfer on sm_90a and the consumer Blackwell targets. Descriptor-
driven TMA (tensor maps) is not printed and stays open (manager ruling 2026-11-13). Apple and
the CPU have no bulk copy, so the copy is refused by name at capture, naming bulk.copy as NVIDIA only; the row is
unsupported. The first refusal the kernel meets on those targets is its mbarrier.init, which is also NVIDIA only.
tests/integration/test_async_feature_refusals.py asserts the bulk.copy refusal alone, and WarpSpecialized's refusal.
"""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

from krn import Blocks, Vector, block, grid, kernel, shared_array, thread
from krn import types as T
from krn.errors import TargetError
from krn.lang.nv import bulk, mbarrier


@kernel
def bulk_copy_tile(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = shared_array(T.i32, 256)
    bar = shared_array(T.u64, 1)
    t = thread.index().x
    b = block.index().x
    if t == 0:
        mbarrier.init(bar[0], 1)
    block.sync()
    if t == 0:
        mbarrier.arrive_expect_tx(bar[0], 1024)
        bulk.copy(tile[0], x[b * 256], 1024, bar[0])
    mbarrier.wait_parity(bar[0], 0)
    block.sync()
    out[grid.thread_rank()] = tile[t]


@setup
def check(data, device):
    (values,) = data.inputs
    x = np.floor(values).astype(np.int32).reshape(-1)
    out = np.zeros_like(x)
    try:
        bulk_copy_tile[device](x, out, launch=Blocks(x.size // 256, threads=256))
    except TargetError as error:
        assert "NVIDIA only" in str(error) and device.target.arch in str(error), str(error)
        raise NamedRefusal(f"unsupported on {device.target.arch}: {error.reason}") from error
    data.check(out.astype(np.float64))
