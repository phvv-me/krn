"""Correctness folder C4 (cluster and distributed shared memory) in krn: two-block clusters exchange their tiles through
dsmem.load, against the partner-row reference of common.py.

A cluster launch and its barriers exist on sm_90a and later only. Every other target refuses the cluster barrier by name
at capture (cluster.sync needs CLUSTERS, with the targets that have it), so this version's row is unsupported there.
tests/integration/test_async_feature_refusals.py asserts those refusals on every device that lacks CLUSTERS.
"""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Blocks, Vector, cluster, grid, kernel, shared_array, thread
from krn import types as T
from krn.errors import TargetError
from krn.lang.nv import dsmem

THREADS = 128


@kernel
def exchange_tiles(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = shared_array(T.i32, 128)
    i = grid.thread_rank()
    t = thread.index().x
    tile[t] = x[i]
    cluster.sync()
    partner = dsmem.load(tile[t], (cluster.block_rank() + 1) % cluster.num_blocks())
    cluster.sync()
    out[i] = partner


@setup
def check(data, bench, device):
    (values,) = data.inputs
    x = krn.tensor(np.floor(values).astype(np.int32).reshape(-1), device=device)
    out = krn.empty(x.shape[0], dtype=T.i32, device=device)
    try:
        bench(exchange_tiles[device])(x, out, launch=Blocks(values.shape[0], threads=THREADS, cluster=(2, 1, 1)))
    except TargetError as error:
        assert "cluster" in str(error) and device.target.arch in str(error), str(error)
        raise NamedRefusal(f"unsupported on {device.target.arch}: {error.reason}") from error
    data.check(out.numpy().astype(np.float64))
