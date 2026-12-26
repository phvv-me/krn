"""Correctness folder M3 (bulk copy, cp.async.bulk) in krn: each block's 256 values come into shared memory through
one bulk copy on an mbarrier, then every thread reads its own element. The result must equal a direct copy, against
common.py. The host passes the integer parts, as it does to every other language; a packed input is decoded and its
integer parts taken on the device, in the timed call.

A bulk copy is cp.async.bulk, a descriptor-free bulk transfer on sm_90a and the consumer Blackwell targets. Descriptor-
driven TMA (tensor maps) is not printed and stays open (manager ruling 2026-11-13). The benchmark consults the
compiler's bulk.copy entry before staging inputs. The integration tests exercise capture's hardware refusal directly.
"""

from functools import partial

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Blocks, Vector, block, grid, items, kernel, math, shared_array, thread
from krn import types as T
from krn.facts import catalog
from krn.lang.nv import bulk, mbarrier
from tests.bench.common.py.block_operands import measure, place_inputs


@kernel
def stage_words[E: T.fp](values: Vector[E], words: Vector[T.i32]) -> None:
    for i in items(words):
        if i < values.shape[0]:
            words[i] = math.floor(values[i].to(T.f32)).to(T.i32)
        else:
            words[i] = 0


@kernel
def bulk_copy_tile(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = shared_array(T.i32, 256)
    bar = shared_array(T.u64, 1)
    t = thread.index().x
    b = block.index().x
    if t == 0:
        mbarrier.init(bar[0], 1)
        thread.fence_proxy_async()
    block.sync()
    if t == 0:
        mbarrier.arrive_expect_tx(bar[0], 1024)
        bulk.copy(tile[0], x[b * 256], 1024, bar[0])
    mbarrier.wait_parity(bar[0], 0)
    block.sync()
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = tile[t]


@setup
def check(data, bench, device):
    entry = catalog.BY_NAME["bulk.copy"]
    if not entry.available_on(device.target):
        raise NamedRefusal(f"{entry.name} is unavailable on {device.target.arch}. {entry.note}")
    with device:
        (values,) = data.inputs
        blocks = (values.size + 255) // 256
        out = krn.empty(values.size, dtype=T.i32, device=device)
        if data.encoded:
            (decoded,), unpack = place_inputs(data, device)
            words = krn.empty(blocks * 256, dtype=T.i32, device=device)
            stages = (*unpack, partial(stage_words, decoded, words))
        else:
            host = np.floor(np.asarray(values, np.float32)).astype(np.int32).reshape(-1)
            words, stages = krn.tensor(np.pad(host, (0, -host.size % 256)), device=device), ()
        measure(bench, stages, bulk_copy_tile, words, out, launch=Blocks(blocks, threads=256))
        data.check(out.numpy())
