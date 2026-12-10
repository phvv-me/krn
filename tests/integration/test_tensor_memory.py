import numpy as np
import pytest

import krn
from krn import Blocks, Feature, Matrix, block, kernel, shared_array, thread
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Target
from krn.lang.nv import mbarrier, tcgen05

THREADS = 128
COLUMNS = 64
TENSOR_MEMORY_TARGETS = ("sm_100a", "sm_103a", "sm_107a")
SEQUENCE = (
    "tcgen05.alloc",
    "tcgen05.relinquish_alloc_permit",
    "mbarrier.init.",
    "fence.proxy.async",
    "tcgen05.fence::after_thread_sync",
    "tcgen05.mma.cta_group::1.kind::f16",
    "tcgen05.commit",
    "mbarrier.try.wait.parity",
    "tcgen05.ld.sync.aligned.32x32b",
    "tcgen05.dealloc",
)


@kernel
def ones_product(out: Matrix[T.f32], idesc: T.u32) -> None:
    a_tile = shared_array(T.bf16, 2048)
    b_tile = shared_array(T.bf16, 1024)
    slot = shared_array(T.u32, 1)
    bar = shared_array(T.u64, 1)
    t = block.thread_rank()
    if t < 32:
        tcgen05.alloc(slot[0], 64)
        tcgen05.relinquish()
    if t == 0:
        mbarrier.init(bar[0], 1)
    for n in range(16):
        a_tile[t + T.u32(n) * block.num_threads()] = 1.0
    for n in range(8):
        b_tile[t + T.u32(n) * block.num_threads()] = 1.0
    thread.fence_proxy_async()
    tcgen05.fence_before()
    block.sync()
    tcgen05.fence_after()
    if t == 0:
        left, right = tcgen05.descriptor(a_tile[0], 128, 256), tcgen05.descriptor(b_tile[0], 128, 256)
        tcgen05.mma(slot[0], left, right, idesc, 0)
        tcgen05.commit(bar[0])
    mbarrier.wait_parity(bar[0], 0)
    tcgen05.fence_after()
    for column in range(64):
        out[t, column] = tcgen05.load(slot[0] + (t // 32 << 21) + column)
    tcgen05.fence_before()
    block.sync()
    if t < 32:
        tcgen05.dealloc(slot[0], 64)


def _arguments() -> tuple[np.ndarray, np.uint32]:
    return np.zeros((THREADS, COLUMNS), np.float32), np.uint32(tcgen05.instruction(THREADS, COLUMNS, T.bf16))


def test_a_product_in_tensor_memory_sums_k_of_16_exactly_on_every_device_that_has_it() -> None:
    for device in krn.devices():
        with device:
            if not device.target.has(Feature.TENSOR_MEMORY):
                continue
            out, idesc = _arguments()
            ones_product(out, idesc, launch=Blocks(1, threads=THREADS))
            np.testing.assert_array_equal(out, np.full_like(out, 16))


def test_tensor_memory_is_refused_by_name_on_every_device_that_lacks_it() -> None:
    for device in krn.devices():
        with device:
            if device.target.has(Feature.TENSOR_MEMORY):
                continue
            with pytest.raises(TargetError) as caught:
                ones_product(*_arguments(), launch=Blocks(1, threads=THREADS))
            text = str(caught.value)
            assert all(name in text for name in ("tcgen05.alloc", "TENSOR_MEMORY", device.target.arch)), text


def test_the_tcgen05_sequence_is_emitted_in_program_order_for_every_tensor_memory_target() -> None:
    out, idesc = _arguments()
    for arch in TENSOR_MEMORY_TARGETS:
        target = Target.of(arch)
        captured = krn.debug.capture(ones_product, out, idesc, target=target)
        source = krn.debug.emit(captured, target, launch=Blocks(1, threads=THREADS))
        calls = "\n".join(line for line in source.splitlines() if "call " in line)
        previous = -1
        for instruction in SEQUENCE:
            previous = calls.index(instruction, previous + 1)


def test_the_warp_level_block_scaled_targets_and_hopper_have_no_tensor_memory() -> None:
    out, idesc = _arguments()
    for arch in ("sm_90a", "sm_120a", "sm_121a"):
        target = Target.of(arch)
        assert not target.has(Feature.TENSOR_MEMORY)
        with pytest.raises(TargetError, match=f"TENSOR_MEMORY.*{arch}|{arch}.*TENSOR_MEMORY"):
            krn.debug.emit(krn.debug.capture(ones_product, out, idesc, target=target), target)
