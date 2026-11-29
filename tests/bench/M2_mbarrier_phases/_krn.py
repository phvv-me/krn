"""Correctness folder M2 (mbarrier phases) in krn: two phases of one shared mbarrier with 256 arrivals each, against
the reference of common.py.

mbarrier.init, arrive and wait are NVIDIA instructions (sm_80 and up for init and arrive, sm_90 for the phase waits in
the transaction forms). Apple and the CPU have no mbarrier, so the launch is refused by name at capture, naming
mbarrier.init as NVIDIA only. That refusal is this version's named error, and the row is unsupported there.
tests/integration/test_async_feature_refusals.py asserts the refusal on every device without mbarrier.
"""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Blocks, Vector, block, grid, kernel, shared_array, thread
from krn import types as T
from krn.errors import TargetError
from krn.lang.nv import mbarrier


@kernel
def two_phases(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    bar = shared_array(T.u64, 1)
    slot = shared_array(T.i32, 256)
    t = thread.index().x
    i = grid.thread_rank()
    if t == 0:
        mbarrier.init(bar[0], 256)
    block.sync()
    slot[t] = x[i]
    first = mbarrier.arrive(bar[0])
    mbarrier.wait(bar[0], first)
    slot[t] = slot[t] * 2
    second = mbarrier.arrive(bar[0])
    mbarrier.wait(bar[0], second)
    out[i] = slot[t] + 1


@setup
def check(data, bench, device):
    (values,) = data.inputs
    x = krn.tensor(np.floor(values).astype(np.int32).reshape(-1), device=device)
    out = krn.empty(x.shape[0], dtype=T.i32, device=device)
    try:
        bench(two_phases[device])(x, out, launch=Blocks(x.shape[0] // 256, threads=256))
    except TargetError as error:
        assert "NVIDIA only" in str(error) and device.target.arch in str(error), str(error)
        raise NamedRefusal(f"unsupported on {device.target.arch}: {error.reason}") from error
    data.check(out.numpy().astype(np.float64))
