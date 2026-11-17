"""Compile-time errors that name the missing feature, its line and the targets that would work, before any launch

The target is a constant of the capture, so a kernel that needs something the target lacks fails before any launch,
with the line of your own code: at capture, or at the backend's admission when a tile does not fit the target. Nothing
is launched here, so the refusals are read, not run. `block_sum` is a complete reduction over a block of 1024 threads,
warp sums, one slot per warp in shared memory, then the first warp adds the slots, so the kernel is right if it is
copied, and every owned target captures it. A cluster barrier needs clusters, which the RTX 4090 target sm_89 and the
Apple M4 target apple_m4 both lack, and its refusal names the feature and the targets that have it. A GEMM asking for
4 stages of 128 x 128 x 64 needs 128 KB of shared memory and is refused on sm_89 and on an RTX 50 (99 KB) with the
arithmetic, and on apple_m4, whose 32 KB of threadgroup memory the same tile also exceeds.
`schedule=WarpSpecialized()` is a request, not a hint: without bulk copies and a specialized lowering it raises
`TargetError`, where `AUTO` lets the compiler pick what the target has. The last line captures the card's own target,
which is the one that will compile for it.

Milestone: 1
Topics: diagnostics, TargetError, capture, targets
Needs: 300_diagnostics_render_a_useful_failure
"""

import logging
from pathlib import Path

import krn
from krn import (
    AUTO,
    Auto,
    Const,
    Kernel,
    Matrix,
    Vector,
    WarpSpecialized,
    block,
    cluster,
    grid,
    kernel,
    pipelined,
    shared_array,
    static_assert,
    struct,
    target,
    targets,
    warp,
    zeros,
)
from krn import types as T
from krn.debug import capture, emit
from krn.errors import CaptureError

log = logging.getLogger("305_diagnostics_read_compile_errors")
THIS = Path(__file__).resolve()
OWNED = tuple(targets.Target.of(arch) for arch in ("sm_89", "sm_120a", "apple_m4"))
RTX_4090, RTX_5080, APPLE = OWNED


@kernel
def butterfly_steps(width: int) -> int:
    """Rounds of an xor butterfly over `width` lanes."""
    return width.bit_length() - 1


@kernel
def block_sum(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    """Warp sums, one slot per warp in shared memory, then the first warp adds the slots: a block of 1024 threads."""
    static_assert(target.warp_size & (target.warp_size - 1) == 0, "the lane count must be a power of two")
    slots = shared_array(T.f32, 1024 // target.warp_size)
    i = grid.thread_rank()
    total = x[i] if i < x.shape[0] else T.f32(0.0)
    for step in range(butterfly_steps(target.warp_size)):  # unrolled: 5 rounds for 32 lanes, 6 for 64
        total += warp.shfl_xor(total, 1 << step)
    if warp.lane() == 0:
        slots[warp.index()] = total
    block.sync()
    if warp.index() == 0:
        total = slots[warp.lane()] if warp.lane() < slots.shape[0] else T.f32(0.0)
        for step in range(butterfly_steps(target.warp_size)):
            total += warp.shfl_xor(total, 1 << step)
        if warp.lane() == 0:
            out[block.index().x] = total


@kernel
def clustered_sum(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    """Each block of a cluster waits at the cluster barrier before it writes: clusters need Hopper or a newer target."""
    i = grid.thread_rank()
    cluster.sync()
    out[i] = x[i]


@struct
class GemmTiling:
    bm: Const[int] = 128
    bn: Const[int] = 128
    bk: Const[int] = 32
    stages: Const[int | Auto] = AUTO


@kernel
def gemm(a: Matrix[T.f16], b: Matrix[T.f16], c: Matrix[T.f32], t: GemmTiling) -> None:
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk, stages=t.stages):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


@kernel
def gemm_warp_specialized(a: Matrix[T.f16], b: Matrix[T.f16], c: Matrix[T.f32], t: GemmTiling) -> None:
    """The same body asking for producer and consumer warps: a request the target must be able to run (TMA)."""
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk, schedule=WarpSpecialized()):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


def refusal(kernel_: Kernel, target_: targets.Target, consts: dict[str, dict[str, int]] | None = None) -> str | None:
    """The first line of the refusal that capturing `kernel_` for `target_` raises, or None when it captures."""
    try:
        capture(kernel_, consts=consts, target=target_)
    except CaptureError as error:
        return str(error).splitlines()[0].replace(f"{THIS.parent}/", "")
    return None


def admission(kernel_: Kernel, target_: targets.Target, consts: dict[str, dict[str, int]]) -> str | None:
    """The first line of the refusal that the backend's admission raises after capture, or None when it admits the
    kernel: a tile's shared memory is checked there, not at capture."""
    try:
        emit(capture(kernel_, consts=consts, target=target_), target_)
    except CaptureError as error:
        return str(error).splitlines()[0].replace(f"{THIS.parent}/", "")
    return None


def main() -> None:
    device = krn.device()

    log.info("[capture] block_sum captures on every owned target")
    for arch in OWNED:
        found = refusal(block_sum, arch)
        log.info("[capture]   %-9s %s", arch.arch, found or "captures")
        assert found is None, found

    log.info("[capture] a cluster barrier needs clusters")
    for arch in (RTX_4090, APPLE):
        clusters = refusal(clustered_sum, arch)
        assert clusters is not None and f"cluster.sync is not available on {arch.arch}" in clusters, clusters
        assert "CLUSTERS" in clusters, clusters
        log.info("[capture]   %-9s %s", arch.arch, clusters)

    log.info("[capture] gemm with a 128 x 128 x 64 tile and 4 stages needs 128 KB of shared memory")
    tiling = {"t": {"bm": 128, "bn": 128, "bk": 64, "stages": 4}}
    tiled = {arch.arch: admission(gemm, arch, tiling) for arch in (RTX_4090, RTX_5080, APPLE)}
    for name, found in tiled.items():
        log.info("[capture]   %-9s %s", name, found or "captures")
        assert found is not None and "stages=AUTO" in found, found
    assert tiled["sm_89"] is not None and tiled["sm_120a"] is not None and tiled["apple_m4"] is not None, tiled
    assert "131072" in tiled["sm_89"] and "131072" in tiled["sm_120a"], tiled
    assert "101376" in tiled["sm_89"] and "101376" in tiled["sm_120a"], tiled
    assert "ASYNC_COPY" in tiled["apple_m4"], tiled

    log.info("[capture] gemm that asks for a warp-specialized pipeline needs bulk copies")
    for arch in OWNED:
        refused = refusal(gemm_warp_specialized, arch)
        assert refused is not None and f"WarpSpecialized is not available on {arch.arch}" in refused, refused
        assert "Instead: use schedule=AUTO" in refused, refused
        log.info("[capture]   %-9s refused: %s", arch.arch, refused)

    own = refusal(block_sum, device.target)
    assert own is None, own
    log.info("[capture] the card's own target, %s, captures block_sum", device.target.arch)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
