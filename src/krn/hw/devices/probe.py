"""Probe compiles: what a device's toolchain accepts, found by compiling one small kernel per feature, never running it.

Each kernel uses its feature as a user would. `Kernel.explain` compiles it for the device it is placed on, and a launch
never follows. A kernel that compiles, and whose explanation shows the feature in use, says the toolchain accepts the
feature there; a refusal says it does not; any other failure says nothing. Most refusals are krn's own gates reading the
target's row, so a False that agrees with the row is a weaker answer than a True, and a disagreement with the row is the
informative case. `probe_compile` is lazy, so discovery never pays for it, and it keeps its answers in memory and under
`cache.dir`, by device, driver, toolchain and krn version.
"""

import json
import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import ml_dtypes
import numpy as np

from ... import (
    Blocks,
    Feature,
    Matrix,
    T,
    Vector,
    atomic,
    block,
    cluster,
    grid,
    items,
    kernel,
    pipelined,
    shared_array,
    warp,
    zeros,
)
from ..._internals.artifacts import ArtifactIdentity, ArtifactStore
from ..._internals.layers import CompilerIdentity, RuntimeIdentity
from ..._internals.route import FRONTEND, RouteIdentity
from ...debug import Explanation
from ...errors import CaptureError, TargetError
from ...frontend.geometry import Geometry
from ...frontend.kernel import Kernel
from ...lang.nv import atomic_system, bulk, mbarrier
from ...runtime.settings import current_settings
from .constants import PROBED

WARP = 32
BULK_BYTES = 1024
SCALED_TILE = 64
NS_PER_MS = 1_000_000
TENSOR_MEMORY_FAMILY = "tcgen05."
WHOLE_TILES = "matmul2d"
QUAD = np.dtype([("low", np.uint64), ("high", np.uint64)])
HELD: dict[str, Mapping[Feature, bool]] = {}

if TYPE_CHECKING:
    from ...runtime.api import Device, HostArgument

log = logging.getLogger(__name__)


@kernel
def shared_exchange(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    tile = shared_array(T.f32, 32)
    i, t = grid.thread_rank(), block.thread_rank()
    tile[t] = x[i]
    block.sync()
    out[i] = tile[t ^ 1]


@kernel
def shuffle_neighbor(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.shfl_xor(x[i], 1)


@kernel
def vote_positive(x: Vector[T.i32], out: Vector[T.u1]) -> None:
    i = grid.thread_rank()
    out[i] = warp.any(x[i] > 0)


@kernel
def count_wide(x: Vector[T.u64], out: Vector[T.u64]) -> None:
    i = grid.thread_rank()
    atomic.add(out, 0, x[i])


@kernel
def square_double(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x):
        out[i] = x[i] * x[i]


@kernel
def double_quad(x: Vector[T.f128], out: Vector[T.f128]) -> None:
    for i in items(x):
        out[i] = x[i] + x[i]


@kernel
def product_of_halves(a: Matrix[T.f16], b: Matrix[T.f16], c: Matrix[T.f32]) -> None:
    rows, cols = block.tile(32, 32)
    acc = zeros(T.f32, 32, 32)
    for ks in pipelined(a.shape[1], 16):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


@kernel
def product_where_tiles_lie(a: Matrix[T.f16], b: Matrix[T.f16], c: Matrix[T.f32]) -> None:
    rows, cols = block.tile(64, 64)
    acc = zeros(T.f32, 64, 64)
    for ks in pipelined(a.shape[1], 64):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


@kernel
def product_in_three_stages(a: Matrix[T.f16], b: Matrix[T.f16], c: Matrix[T.f32]) -> None:
    rows, cols = block.tile(32, 32)
    acc = zeros(T.f32, 32, 32)
    for ks in pipelined(a.shape[1], 16, stages=3):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


@kernel
def copy_in_bulk(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = shared_array(T.i32, 256)
    bar = shared_array(T.u64, 1)
    mbarrier.init(bar[0], 256)
    block.sync()
    bulk.copy(tile[0], x[0], BULK_BYTES, bar[0])
    block.sync()
    out[grid.thread_rank()] = tile[block.thread_rank()]


@kernel
def sync_grid(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = x[i]
    grid.sync()
    x[i] = out[i ^ 1]


@kernel
def sync_cluster(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = x[i]
    cluster.sync()


@kernel
def add_across_system(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        atomic_system.add(out[0], x[i])


@kernel
def product_with_scales(
    a: Matrix[T.f8e4m3fn],
    a_scales: Matrix[T.e8m0],
    w: Matrix[T.f8e4m3fn],
    w_scales: Matrix[T.e8m0],
    c: Matrix[T.f32],
) -> None:
    rows, cols = block.tile(SCALED_TILE, SCALED_TILE)
    acc = zeros(T.f32, SCALED_TILE, SCALED_TILE)
    for step in range(a.shape[1] // SCALED_TILE):
        first = T.u32(step)
        ks, runs = first.tile(SCALED_TILE), first.tile(SCALED_TILE // WARP)
        acc += a[rows, ks].scaled(a_scales[rows, runs]) @ w[cols, ks].scaled(w_scales[cols, runs]).transpose()
    c[rows, cols] = acc


def _compiled(explanation: Explanation) -> bool:
    """A kernel that compiles has used its feature, when its lowering has no fallback."""
    return True


def _used_matrix_unit(explanation: Explanation) -> bool:
    """Whether the product's dot took a matrix unit, not the fold of fused multiply-adds."""
    return any(what.startswith("dot") and route != "fma" for what, route, _ in explanation.decisions)


def _used_whole_tiles(explanation: Explanation) -> bool:
    """Whether the product's dot took the unit that multiplies whole tiles where they lie in memory."""
    return any(
        what.startswith("instruction of the dot") and text == WHOLE_TILES for what, text, _ in explanation.decisions
    )


def _scaled_by(explanation: Explanation, *, tensor_memory: bool) -> bool:
    """Whether the block-scaled product's dot took a `tcgen05` instruction, or the warp-level one.

    tensor_memory: True asks for the `tcgen05` family, False for any other block-scaled instruction.
    """
    taken = (text for what, text, _ in explanation.decisions if what.startswith("instruction of the dot"))
    return any(text.startswith(TENSOR_MEMORY_FAMILY) is tensor_memory for text in taken)


def _zeros(dtype: type | np.dtype, *shape: int) -> np.ndarray:
    return np.zeros(shape, dtype)


def _pair(dtype: type | np.dtype, count: int = WARP) -> tuple[np.ndarray, np.ndarray]:
    return _zeros(dtype, count), _zeros(dtype, count)


def _halves(side: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _zeros(np.float16, side, 64), _zeros(np.float16, 64, side), _zeros(np.float32, side, side)


def _scaled_bytes() -> tuple[HostArgument, ...]:
    codes, scales = ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e8m0fnu
    return (
        _zeros(codes, 64, 64),
        _zeros(scales, 64, 2),
        _zeros(codes, 64, 64),
        _zeros(scales, 64, 2),
        _zeros(np.float32, 64, 64),
    )


@dataclass(frozen=True)
class Probe:
    """One feature's probe: the kernel that uses it, the arguments and launch it compiles for, and what its explanation
    must show for the feature to count as used."""

    feature: Feature
    kernel: Kernel
    arguments: Callable[[], tuple[HostArgument, ...]]
    launch: Geometry | None = None
    used: Callable[[Explanation], bool] = _compiled

    def _explain(self, device: Device) -> Explanation:
        with device:
            return self.kernel.explain(*self.arguments(), launch=self.launch)

    def answer(self, device: Device) -> Mapping[Feature, bool]:
        """The feature on `device`, or nothing when the compile fails for a reason that is not the feature.

        True when the kernel compiles and uses the feature, False when `device` refuses it or compiles the kernel
        without it."""
        try:
            explanation = self._explain(device)
        except TargetError as refusal:
            log.info("[device %s] %s: refused, %s", device.target.arch, self.feature, refusal.message)
            return {self.feature: False}
        except CaptureError as failure:
            log.warning("[device %s] %s: no answer, %s", device.target.arch, self.feature, failure.message)
            return {}
        return {self.feature: self.used(explanation)}


PROBES = (
    Probe(Feature.SHARED_MEMORY, shared_exchange, lambda: _pair(np.float32), Blocks(1, threads=WARP)),
    Probe(Feature.WARP_SHUFFLE, shuffle_neighbor, lambda: _pair(np.float32), Blocks(1, threads=WARP)),
    Probe(Feature.WARP_VOTE, vote_positive, lambda: (_zeros(np.int32, WARP), _zeros(np.bool_, WARP)), Blocks(1, WARP)),
    Probe(Feature.ATOMICS_64, count_wide, lambda: _pair(np.uint64), Blocks(1, threads=WARP)),
    Probe(Feature.FLOAT64, square_double, lambda: _pair(np.float64)),
    Probe(Feature.FLOAT128, double_quad, lambda: _pair(QUAD)),
    Probe(Feature.TENSOR_CORE, product_of_halves, _halves, used=_used_matrix_unit),
    Probe(Feature.ASYNC_COPY, product_in_three_stages, _halves, used=_used_matrix_unit),
    Probe(Feature.BULK_COPY, copy_in_bulk, lambda: _pair(np.int32, 256), Blocks(1, threads=256)),
    Probe(Feature.GRID_SYNC, sync_grid, lambda: _pair(np.int32, 256), Blocks(2, threads=128)),
    Probe(Feature.CLUSTERS, sync_cluster, lambda: _pair(np.int32, 256), Blocks(2, threads=128, cluster=(2, 1, 1))),
    Probe(Feature.SYSTEM_ATOMICS, add_across_system, lambda: (_zeros(np.uint32, 8), _zeros(np.uint32, 1))),
    Probe(Feature.BLOCK_SCALED_MMA, product_with_scales, _scaled_bytes, used=partial(_scaled_by, tensor_memory=False)),
    Probe(Feature.TENSOR_MEMORY, product_with_scales, _scaled_bytes, used=partial(_scaled_by, tensor_memory=True)),
    Probe(Feature.TENSOR_OPS, product_where_tiles_lie, lambda: _halves(64), used=_used_whole_tiles),
)

_LOCK = threading.Lock()


def probe_compile(device: Device) -> Mapping[Feature, bool]:
    """What `device`'s toolchain accepts (True) or refuses (False), by compiling a kernel per feature.

    A feature no kernel tests, or whose compile failed for another reason, is absent. The first call for a device
    compiles about a dozen kernels, so make it lazily and never at discovery; later calls read memory, and a later
    process reads `cache.dir` while the device, driver, toolchain and krn version are the same.

    device: a device of `krn.devices()`.
    """
    identity = _identity(device)
    with _LOCK:
        if (held := HELD.get(identity.digest)) is None:
            recalled = _recalled(identity)
            held = HELD[identity.digest] = _measured(device, identity) if recalled is None else recalled
        PROBED[device.adapter.architecture] = held
    return held


def _identity(device: Device) -> ArtifactIdentity:
    """What the answers depend on: the device, its driver and toolchain, krn, and the probes themselves."""
    adapter, driver = device.adapter, device.adapter.driver or "none"
    route = RouteIdentity(
        frontend=FRONTEND,
        adapter="krn.hw.probe",
        lowering=(CompilerIdentity(name="krn", vendor="krn", version=FRONTEND),),
        native=device.toolchain,
        bridge=f"driver {driver}",
        runtime=RuntimeIdentity(
            name=adapter.backend or str(adapter.kind), vendor=adapter.vendor.name.lower(), version=driver
        ),
        target=device.target.arch,
    )
    return ArtifactIdentity(
        route=route,
        flags=(device.token,),
        semantic="probe compile",
        source_digest=ArtifactIdentity.digest_of(Path(__file__).read_text()),
    )


def _store() -> ArtifactStore | None:
    """The store under `cache.dir`, None when the disk cache is off."""
    cache = current_settings().cache
    return (
        None if cache.kept is None else ArtifactStore(cache.kept / "probe", suffix=".probe", max_bytes=cache.disk_bytes)
    )


def _recalled(identity: ArtifactIdentity) -> Mapping[Feature, bool] | None:
    """The answers an earlier process stored for `identity`, None when there are none."""
    if (store := _store()) is None or (stored := store.load(identity)) is None:
        return None
    return MappingProxyType({Feature(name): found for name, found in json.loads(stored.payload).items()})


def _measured(device: Device, identity: ArtifactIdentity) -> Mapping[Feature, bool]:
    """Compile every probe for `device`, and keep the answers under `cache.dir`."""
    start = time.perf_counter_ns()
    answers: dict[Feature, bool] = {}
    for probe in PROBES:
        answers |= probe.answer(device)
    milliseconds = (time.perf_counter_ns() - start) // NS_PER_MS
    log.info("[device %s] probed %d features in %d ms", device.target.arch, len(answers), milliseconds)
    if (store := _store()) is not None:
        store.save(
            identity,
            json.dumps({feature.value: found for feature, found in answers.items()}).encode(),
            {"ms": milliseconds},
        )
    return MappingProxyType(answers)
