"""The grid, cluster, mbarrier, bulk-copy and async-copy features on every device `krn.devices()` lists. A target that
lacks a feature refuses the kernel by name, at capture or at launch, and the refusal names the feature and the target.
Each test asserts that refusal on every device without the feature. A device that has the feature is covered by its
examples/kernelbench row (C3, C4, M1, M2, M3), which runs the same construct exactly.

The last test is a contract that does not yet hold: a target without ASYNC_COPY is expected to refuse an explicit
`pipelined(..., stages=n)` by name, but krn lowers the copy ring synchronously there, so the test stays red until the
owner decides the rule (CONTRIBUTING rule 14 against the catalog's synchronous lowering of async_copy on apple and cpu).
"""

import numpy as np
import pytest

import krn
from krn import (
    Blocks,
    Const,
    Matrix,
    Tiles,
    Vector,
    WarpSpecialized,
    block,
    cluster,
    grid,
    kernel,
    pipelined,
    shared_array,
    thread,
    zeros,
)
from krn import types as T
from krn.errors import TargetError
from krn.facts import catalog
from krn.facts.targets import Feature
from krn.lang.nv import bulk, dsmem, mbarrier

THREADS = 128


@kernel
def grid_barrier(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = x[i]
    grid.sync()


@kernel
def cluster_barrier(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = x[i]
    cluster.sync()


@kernel
def copy_blocks(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = x[i]


@kernel
def partner_tile(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = shared_array(T.i32, 128)
    i = grid.thread_rank()
    t = thread.index().x
    tile[t] = x[i]
    out[i] = dsmem.load(tile[t], 0)


@kernel
def init_barrier(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    bar = shared_array(T.u64, 1)
    mbarrier.init(bar[0], 256)
    block.sync()
    out[grid.thread_rank()] = x[grid.thread_rank()]


@kernel
def bulk_one_tile(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = shared_array(T.i32, 256)
    bar = shared_array(T.u64, 1)
    bulk.copy(tile[0], x[0], 1024, bar[0])
    block.sync()
    out[grid.thread_rank()] = tile[thread.index().x]


@kernel
def warp_specialized_copies(a: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8, schedule=WarpSpecialized()):
        acc += a[rows, ks]
    out[rows, cols] = acc


@kernel
def staged_copies(a: Matrix[T.i32], out: Matrix[T.i32], stages: Const[int]) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8, stages=stages):
        acc += a[rows, ks]
    out[rows, cols] = acc


def _refused(error: TargetError, *names: str, arch: str) -> None:
    text = str(error)
    missing = [name for name in (*names, arch) if name not in text]
    assert not missing, f"the refusal misses {missing}: {text}"


def test_grid_sync_is_refused_by_name_where_no_cooperative_grid_barrier_exists() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        if device.target.has(Feature.GRID_SYNC):
            continue
        with pytest.raises(TargetError) as caught:
            grid_barrier[device](x, np.zeros_like(x), launch=Blocks(2, threads=THREADS))
        _refused(caught.value, "grid.sync", "cooperative", arch=device.target.arch)


def test_a_cluster_barrier_is_refused_by_name_where_clusters_do_not_exist() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        if device.target.has(Feature.CLUSTERS):
            continue
        with pytest.raises(TargetError) as caught:
            cluster_barrier[device](x, np.zeros_like(x), launch=Blocks(2, threads=THREADS, cluster=(2, 1, 1)))
        _refused(caught.value, "cluster.sync", "CLUSTERS", arch=device.target.arch)


def test_a_cluster_launch_is_refused_by_name_where_clusters_do_not_exist() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        if device.target.has(Feature.CLUSTERS):
            continue
        with pytest.raises(TargetError) as caught:
            copy_blocks[device](x, np.zeros_like(x), launch=Blocks(2, threads=THREADS, cluster=(2, 1, 1)))
        _refused(caught.value, "cluster", arch=device.target.arch)


def test_distributed_shared_memory_is_refused_by_name_where_clusters_do_not_exist() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        if device.target.has(Feature.CLUSTERS):
            continue
        with pytest.raises(TargetError) as caught:
            partner_tile[device](x, np.zeros_like(x), launch=Blocks(2, threads=THREADS, cluster=(2, 1, 1)))
        _refused(caught.value, "dsmem.load", "CLUSTERS", arch=device.target.arch)


def test_mbarrier_is_refused_by_name_where_nvidia_mbarriers_do_not_exist() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        if catalog.BY_NAME["mbarrier.init"].available_on(device.target):
            continue
        with pytest.raises(TargetError) as caught:
            init_barrier[device](x, np.zeros_like(x), launch=Blocks(2, threads=THREADS))
        _refused(caught.value, "mbarrier.init", "NVIDIA only", arch=device.target.arch)


def test_a_bulk_copy_is_refused_by_name_where_bulk_copies_do_not_exist() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        if device.target.has(Feature.BULK_COPY):
            continue
        with pytest.raises(TargetError) as caught:
            bulk_one_tile[device](x, np.zeros_like(x), launch=Blocks(2, threads=THREADS))
        _refused(caught.value, "bulk.copy", "NVIDIA only", arch=device.target.arch)


def test_warp_specialized_is_refused_by_name_where_bulk_copies_do_not_exist() -> None:
    a = np.arange(32 * 32, dtype=np.int32).reshape(32, 32)
    for device in krn.devices():
        if device.target.has(Feature.BULK_COPY):
            continue
        with pytest.raises(TargetError) as caught:
            warp_specialized_copies[device](a, np.zeros((32, 8), np.int32), launch=Tiles((32, 8), (8, 8)))
        _refused(caught.value, "WarpSpecialized", "BULK_COPY", arch=device.target.arch)


def test_an_explicit_stage_count_is_refused_by_name_where_async_copy_is_missing() -> None:
    a = np.arange(32 * 64, dtype=np.int32).reshape(32, 64)
    for device in krn.devices():
        if device.target.has(Feature.ASYNC_COPY):
            continue
        with pytest.raises(TargetError) as caught:
            staged_copies[device](a, np.zeros((32, 8), np.int32), 2, launch=Tiles((32, 8), (8, 8)))
        _refused(caught.value, "ASYNC_COPY", arch=device.target.arch)
