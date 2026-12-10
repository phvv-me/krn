from dataclasses import replace

from .._internals.arithmetic import ceildiv
from .._internals.dataclass import value
from ..facts.targets import CPU, Target
from ..frontend.geometry import Blocks, Geometry, Items, Tiles
from ..runtime.settings import Settings, current_settings
from .heuristics import DEFAULTS, admit_whole_warps
from .heuristics import threads as default_threads
from .ir import Kernel
from .space import joins

CPU_WORKERS = CPU.workers
SHORTEST_RUN = 16


@value
class Plan:
    """The schedule of one launch: `launch` as asked, `grid` the blocks along x, y and z, `threads` per block, `items`
    each thread walks, and `rows` the choices as (what, value, what decided it)."""

    launch: Geometry
    grid: tuple[int, int, int]
    threads: int
    items: int
    rows: tuple[tuple[str, str, str], ...]


def plan(kernel: Kernel, launch: Geometry, target: Target, *, tile_threads: int | None = None, walked: int = 1) -> Plan:
    """The grid and the threads per block of `launch` on `target`.

    walked: the elements one item walks, where the caller holds the launch's tensors."""
    settings = current_settings()
    threads, threads_why = _threads(kernel, target, tile_threads, settings)
    per_thread = settings.schedule.unroll or DEFAULTS.unroll
    per_thread_why = "settings schedule.unroll" if settings.schedule.unroll else "the default"
    if not any(axis.strided for axis in kernel.space):
        per_thread, per_thread_why = 1, "the kernel has no items loop"
    match launch:
        case Items(count=count):
            if target.unroll and not settings.schedule.unroll and per_thread > 1:
                per_thread = _run(count, threads, target.unroll, walked)
                per_thread_why = "a run that leaves each worker blocks"
            elif (
                (blocks := target.resident_blocks)
                and not settings.schedule.unroll
                and per_thread > 1
                and count > threads * per_thread * blocks
                and any(axis.carried for axis in kernel.space)
            ):
                # a loop that carries its names divides only at a thread's start, so a run spreads it
                per_thread, per_thread_why = ceildiv(count, threads * blocks), f"runs in the {blocks} blocks it holds"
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
    return Plan(launch=launch, grid=grid, threads=threads, items=per_thread, rows=rows)


def _walks_alone(kernel: Kernel) -> bool:
    """Whether each thread walks its own run of an `items` loop and meets no other thread.

    Such a kernel shares no array and joins no barrier or collective. A kernel that indexes by its thread's rank alone
    covers what its block covers, and one that can fail keeps a block of threads, since a failure ends its thread's
    run and each item is a lane."""
    return (
        any(axis.strided for axis in kernel.space)
        and kernel.errors is None
        and not kernel.shared
        and kernel.whole_warps is None
        and kernel.single_block is None
        and not any(joins(body) for body in (kernel.body, *(function.body for function in kernel.functions)))
    )


def _run(count: int, threads: int, longest: int, walked: int) -> int:
    """The items one thread of an `items` loop walks on a target whose threads walk runs, for a launch of `count`.

    A run walks at least `SHORTEST_RUN` elements, so an item that walks many has runs down to one item. A kernel that
    can fail keeps 256 threads a block: a floor of 16 items a thread made its block 4,096 items, and 10,000 items of
    100 elements each 3 blocks on any number of cores (2026-12-08). The threads of a block are fixed when the kernel
    compiles and the run is planned at each launch."""
    blocks = 4 * CPU_WORKERS
    return max(ceildiv(SHORTEST_RUN, walked), min(longest, count // (threads * blocks)))


def _threads(kernel: Kernel, target: Target, tile_threads: int | None, settings: Settings) -> tuple[int, str]:
    """The threads of a block when the launch does not name them, and what decided them."""
    if target.loop_blocks and not kernel.tiled and not settings.schedule.element_threads and _walks_alone(kernel):
        return 1, "a CPU runs a block's threads one after another, and no two of them meet"
    pinned = tile_threads if tile_threads is not None else 1 if target.loop_blocks else None
    threads = pinned if kernel.tiled and pinned is not None else default_threads(kernel, settings)
    return threads, _threads_why(kernel, target, tile_threads, settings)


def _threads_why(kernel: Kernel, target: Target, tile_threads: int | None, settings: Settings) -> str:
    """Why `plan` gives a block the threads it does when the launch does not name them."""
    if kernel.tiled and tile_threads is not None:
        return "the backend runs one thread a tile"
    if kernel.tiled and target.loop_blocks:
        return "a CPU runs a tile as one thread"
    if kernel.tiled:
        return "settings schedule.tile_threads" if settings.schedule.tile_threads else "the tile default"
    return "settings schedule.element_threads" if settings.schedule.element_threads else "the element default"
