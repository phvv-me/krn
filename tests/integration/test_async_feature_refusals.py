from pathlib import Path

import numpy as np
import pytest

import krn
from krn import (
    Blocks,
    Feature,
    Matrix,
    Tiles,
    Vector,
    WarpSpecialized,
    block,
    catalog,
    cluster,
    grid,
    kernel,
    pipelined,
    shared_array,
    thread,
    zeros,
)
from krn import types as T
from krn.debug import Artifact, Debug
from krn.errors import CaptureError, TargetError
from krn.facts.targets import Target
from krn.lang.nv import bulk, dsmem, mbarrier

THREADS = 128


@kernel
def grid_barrier(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = x[i]
    grid.sync()
    x[i] = out[i ^ 1]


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


def _refused(error: TargetError, *names: str, arch: str) -> None:
    text = str(error)
    missing = [name for name in (*names, arch) if name not in text]
    assert not missing, f"the refusal misses {missing}: {text}"


def test_grid_sync_is_refused_by_name_where_no_cooperative_grid_barrier_exists() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        with device:
            if device.target.has(Feature.GRID_SYNC):
                continue
            with pytest.raises(TargetError) as caught:
                grid_barrier(x, np.zeros_like(x), launch=Blocks(2, threads=THREADS))
            _refused(caught.value, "grid.sync", "cooperative", arch=device.target.arch)


def test_a_cluster_barrier_is_refused_by_name_where_clusters_do_not_exist() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        with device:
            if device.target.has(Feature.CLUSTERS):
                continue
            with pytest.raises(TargetError) as caught:
                cluster_barrier(x, np.zeros_like(x), launch=Blocks(2, threads=THREADS, cluster=(2, 1, 1)))
            _refused(caught.value, "cluster.sync", "CLUSTERS", arch=device.target.arch)


def test_a_cluster_launch_is_refused_by_name_where_clusters_do_not_exist() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        with device:
            if device.target.has(Feature.CLUSTERS):
                continue
            with pytest.raises(TargetError) as caught:
                copy_blocks(x, np.zeros_like(x), launch=Blocks(2, threads=THREADS, cluster=(2, 1, 1)))
            _refused(caught.value, "cluster", arch=device.target.arch)


def test_distributed_shared_memory_is_refused_by_name_where_clusters_do_not_exist() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        with device:
            if device.target.has(Feature.CLUSTERS):
                continue
            with pytest.raises(TargetError) as caught:
                partner_tile(x, np.zeros_like(x), launch=Blocks(2, threads=THREADS, cluster=(2, 1, 1)))
            _refused(caught.value, "dsmem.load", "CLUSTERS", arch=device.target.arch)


def test_mbarrier_is_refused_by_name_where_nvidia_mbarriers_do_not_exist() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        with device:
            if catalog.BY_NAME["mbarrier.init"].available_on(device.target):
                continue
            with pytest.raises(TargetError) as caught:
                init_barrier(x, np.zeros_like(x), launch=Blocks(2, threads=THREADS))
            _refused(caught.value, "mbarrier.init", "NVIDIA only", arch=device.target.arch)


def test_a_bulk_copy_is_refused_by_name_where_bulk_copies_do_not_exist() -> None:
    x = np.arange(2 * THREADS, dtype=np.int32)
    for device in krn.devices():
        with device:
            if device.target.has(Feature.BULK_COPY):
                continue
            with pytest.raises(TargetError) as caught:
                bulk_one_tile(x, np.zeros_like(x), launch=Blocks(2, threads=THREADS))
            _refused(caught.value, "bulk.copy", "NVIDIA only", arch=device.target.arch)


def test_warp_specialized_is_refused_by_name_where_bulk_copies_do_not_exist() -> None:
    a = np.arange(32 * 32, dtype=np.int32).reshape(32, 32)
    for device in krn.devices():
        with device:
            if device.target.has(Feature.BULK_COPY):
                continue
            with pytest.raises(TargetError) as caught:
                warp_specialized_copies(a, np.zeros((32, 8), np.int32), launch=Tiles((32, 8), (8, 8)))
            _refused(caught.value, "WarpSpecialized", "BULK_COPY", arch=device.target.arch)


def test_offline_cluster_inspection_uses_the_launch_geometry() -> None:
    target = Target.of("sm_90a")
    captured = krn.debug.capture(cluster_barrier, target=target)
    with pytest.raises(CaptureError, match="no cluster shape"):
        krn.debug.emit(captured, target)
    launch = Blocks(2, threads=THREADS, cluster=(2, 1, 1))
    source = krn.debug.emit(captured, target, launch=launch)
    inspected = krn.debug.inspect_kernel(captured, target, launch=launch, artifacts=frozenset({Artifact.SOURCE}))
    assert source == inspected.source
    assert not inspected.phases
    assert "barrier.cluster.arrive" in source
    assert "barrier.cluster.wait" in source


def test_grid_barrier_inspection_saves_both_launch_modules_in_order(tmp_path: Path) -> None:
    target = Target.of("sm_90a")
    captured = krn.debug.capture(grid_barrier, target=target)
    launch = Blocks(2, threads=THREADS)
    keep = Debug(keep=frozenset({Artifact.IR, Artifact.SOURCE}), dump_dir=tmp_path)
    inspection = krn.debug.inspect_kernel(captured, target, launch=launch, debug=keep)
    first, second = inspection.phases
    assert (first.kernel, second.kernel) == ("grid_barrier_phase0", "grid_barrier_phase1")
    assert inspection.source == first.source == krn.debug.emit(captured, target, launch=launch)
    for phase in inspection.phases:
        assert f"@{phase.kernel}(" in phase.source
        assert phase.kernel in phase.ir
        assert (tmp_path / f"{phase.kernel}-{phase.digest}.{phase.source_suffix}").read_text() == phase.source
    saved = inspection.save(tmp_path / "copy")
    assert {p.name for p in saved} == {p.name for p in tmp_path.iterdir() if p.is_file()}
    assert len(saved) == 6


def test_hopper_bulk_copy_publishes_the_barrier_before_the_async_proxy_uses_it() -> None:
    from tests.bench.M3_bulk_copy_tma._krn import bulk_copy_tile

    target = Target.of("sm_90a")
    data = np.empty(512, np.int32)
    captured = krn.debug.capture(bulk_copy_tile, data, data[:257], target=target)
    source = krn.debug.emit(captured, target, launch=Blocks(2, threads=256))
    calls = "\n".join(line for line in source.splitlines() if "call " in line)
    previous = -1
    for instruction in (
        "mbarrier.init.",
        "fence.proxy.async",
        "nvvm.barrier0",
        "mbarrier.arrive.expect.tx",
        "cp.async.bulk.global.to.shared",
        "mbarrier.try.wait.parity",
    ):
        previous = calls.index(instruction, previous + 1)
