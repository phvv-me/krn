"""Correctness folder C4 (cluster and distributed shared memory) in krn: two-block clusters exchange their tiles through
dsmem.load, against the partner-row reference of common.py.

A cluster launch and its barriers exist on sm_90a and later only. Every other target refuses the cluster barrier by name
at capture (cluster.sync needs CLUSTERS, with the targets that have it), so this version's row is unsupported there.
tests/integration/test_async_feature_refusals.py asserts those refusals on every device that lacks CLUSTERS.
"""

from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Blocks, Vector, cluster, grid, kernel, math, shared_array, thread
from krn import types as T
from krn.errors import TargetError
from krn.lang.nv import dsmem
from tests.bench.common.py.block_operands import measure, place_inputs

THREADS = 128


@kernel
def exchange_tiles[E: T.fp](x: Vector[E], out: Vector[T.i32]) -> None:
    tile = shared_array(T.i32, 128)
    i = grid.thread_rank()
    t = thread.index().x
    index = i if i < x.shape[0] else i - THREADS
    tile[t] = math.floor(x[index].to(T.f32)).to(T.i32)
    cluster.sync()
    partner = dsmem.load(tile[t], (cluster.block_rank() + 1) % cluster.num_blocks())
    cluster.sync()
    if i < out.shape[0]:
        out[i] = partner


@setup
def check(data, bench, device):
    with device:
        (rows,), unpack = place_inputs(data, device)
        x = rows.reshape(-1)
        blocks = 2 * ((rows.shape[0] + 1) // 2)
        out = krn.empty(x.shape, dtype=T.i32, device=device)
        try:
            measure(bench, unpack, exchange_tiles, x, out, launch=Blocks(blocks, threads=THREADS, cluster=(2, 1, 1)))
        except TargetError as error:
            assert "cluster" in str(error) and device.target.arch in str(error), str(error)
            raise NamedRefusal(f"unsupported on {device.target.arch}: {error.reason}") from error
        data.check(out.numpy())
