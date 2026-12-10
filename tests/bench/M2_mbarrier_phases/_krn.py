"""Correctness folder M2 (mbarrier phases) in krn: two phases of one shared mbarrier with 256 arrivals each, against
the reference of common.py.

mbarrier.init, arrive and wait are NVIDIA instructions (sm_80 and up for init and arrive, sm_90 for the phase waits in
the transaction forms). Apple and the CPU have no mbarrier, so the launch is refused by name at capture, naming
mbarrier.init as NVIDIA only. That refusal is this version's named error, and the row is unsupported there.
tests/integration/test_async_feature_refusals.py asserts the refusal on every device without mbarrier.
"""

from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Blocks, Vector, block, grid, kernel, math, shared_array, thread
from krn import types as T
from krn.errors import TargetError
from krn.lang.nv import mbarrier
from tests.bench.common.py.block_operands import measure, place_inputs


@kernel
def two_phases[E: T.fp](x: Vector[E], out: Vector[T.i32]) -> None:
    bar = shared_array(T.u64, 1)
    slot = shared_array(T.i32, 256)
    t = thread.index().x
    i = grid.thread_rank()
    if t == 0:
        mbarrier.init(bar[0], 256)
    block.sync()
    slot[t] = math.floor(x[min(i, x.shape[0] - 1)].to(T.f32)).to(T.i32)
    first = mbarrier.arrive(bar[0])
    mbarrier.wait(bar[0], first)
    slot[t] = slot[t] * 2
    second = mbarrier.arrive(bar[0])
    mbarrier.wait(bar[0], second)
    if i < out.shape[0]:
        out[i] = slot[t] + 1


@setup
def check(data, bench, device):
    with device:
        (x,), unpack = place_inputs(data, device)
        out = krn.empty(x.shape[0], dtype=T.i32, device=device)
        try:
            measure(bench, unpack, two_phases, x, out, launch=Blocks((x.shape[0] + 255) // 256, threads=256))
        except TargetError as error:
            assert "NVIDIA only" in str(error) and device.target.arch in str(error), str(error)
            raise NamedRefusal(f"unsupported on {device.target.arch}: {error.reason}") from error
        data.check(out.numpy())
