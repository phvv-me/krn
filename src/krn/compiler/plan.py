"""The schedule of one launch, decided in one place and read by the launcher, the backends and `explain`."""

import os
from dataclasses import replace

from krn._internals.arithmetic import ceildiv
from krn._internals.dataclass import value
from krn.facts.targets import Target
from krn.frontend.geometry import Blocks, Geometry, Items, Tiles
from krn.runtime.settings import Settings, current_settings

from .heuristics import DEFAULTS, admit_whole_warps
from .heuristics import threads as default_threads
from .ir import Kernel


@value
class Plan:
    """The schedule of one launch: `launch` as asked, `grid` the blocks along x, y and z, `threads` per block, and
    `rows` the choices as (what, value, what decided it)."""

    launch: Geometry
    grid: tuple[int, int, int]
    threads: int
    rows: tuple[tuple[str, str, str], ...]


def plan(kernel: Kernel, launch: Geometry, target: Target, *, tile_threads: int | None = None) -> Plan:
    """The grid and the threads per block of `launch` on `target`. A tiled kernel runs one thread per block on a CPU and
    the tile default block on every other target, unless the backend pins `tile_threads` (a tile backend that runs each
    tile as one thread). Items per thread shrink the grid only for a kernel with an `items` loop, which covers any grid.
    `Items(count)` launches the default block, so a kernel that indexes by thread rank runs threads past `count`: those
    must guard the index (or use `items()`), since an element access past its extent is an error on the CPU, not a
    silent write. The launch geometry is not changed to match the count: the checked lowering is the decision (option
    B)."""
    settings = current_settings()
    pinned = tile_threads if tile_threads is not None else 1 if target.loop_blocks else None
    threads = pinned if kernel.tiled and pinned is not None else default_threads(kernel, settings)
    threads_why = _threads_why(kernel, target, tile_threads, settings)
    per_thread = settings.schedule.unroll or DEFAULTS.unroll
    per_thread_why = "settings schedule.unroll" if settings.schedule.unroll else "the default"
    if not any(axis.strided for axis in kernel.space):
        per_thread, per_thread_why = 1, "the kernel has no items loop"
    match launch:
        case Items(count=count):
            if target.unroll and not settings.schedule.unroll and per_thread > 1:
                per_thread, per_thread_why = _run(count, threads, target.unroll), "a run that leaves each worker blocks"
            grid = ceildiv(count, threads * per_thread), 1, 1
            grid_why = "ceil(count / (threads * items per thread))"
        case Blocks(x=x, y=y, z=z, threads=explicit):
            grid, grid_why = (x, y, z), "the launch names it"
            if explicit:
                threads, threads_why = explicit, "the launch names them"
        case Tiles():
            return replace(plan(kernel, launch.blocks, target, tile_threads=tile_threads), launch=launch)
    admit_whole_warps(kernel, threads)
    rows = (
        ("threads", str(threads), threads_why),
        ("items per thread", str(per_thread), per_thread_why),
        ("grid", " x ".join(map(str, grid)), grid_why),
    )
    return Plan(launch=launch, grid=grid, threads=threads, rows=rows)


def _run(count: int, threads: int, longest: int) -> int:
    """The items one thread of an `items` loop walks on a target whose threads walk runs, for a launch of `count`.

    A block is what a worker takes, so the run is as long as leaves 4 blocks for each worker of this host, between
    16 items, below which a run is too short for SIMD lanes, and `longest`, the target's measured best."""
    blocks = 4 * (os.cpu_count() or 1)
    return max(16, min(longest, count // (threads * blocks)))


def _threads_why(kernel: Kernel, target: Target, tile_threads: int | None, settings: Settings) -> str:
    """Why `plan` gives a block the threads it does when the launch does not name them."""
    if kernel.tiled and tile_threads is not None:
        return "the backend runs one thread a tile"
    if kernel.tiled and target.loop_blocks:
        return "a CPU runs a tile as one thread"
    if kernel.tiled:
        return "settings schedule.tile_threads" if settings.schedule.tile_threads else "the tile default"
    return "settings schedule.element_threads" if settings.schedule.element_threads else "the element default"
