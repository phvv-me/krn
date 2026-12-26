"""Dense attention in tiles whose sums stay in registers: the calls they take, their key ranges and their launch."""

from collections.abc import Iterator
from functools import lru_cache
from math import ceil
from time import perf_counter_ns

from ... import Blocks, Tensor
from ..._internals.arithmetic import ceildiv
from ..._internals.dataclass import value
from ...compiler.contract import NumericContract, ReductionOrder
from ...facts.targets import NV, Apple, Target
from ...hw.pace import Pace
from ...runtime.settings import current_settings
from ...types.numbers.floating import f16, f32, fp
from ..candidates import Declined
from ..price import Load, seconds
from ..tiles import takes_whole_tiles
from .constants import LIFT, LINE, MAX_WORKSPACE, MMA, REGISTERS, WIDEST
from .cores import CORE_ROWS, core_tiles
from .plan import PRICED, Plan
from .registers import BLOCK_ROWS, register_tiles
from .sizes import Sizes
from .split import partial_states
from .striped import MOST_PARTS, fold, fold_grid, folds, keeps_rules

CORE_KEYS = 64
HALF_KEYS = 512
HALF_RATE = ("sm_86", "sm_89", "sm_120a")


@value
class Tiles:
    """What a block of `rows` query rows asks of any device, fitted once over the shapes of a sweep.

    start: reads it waits for before its first CORE_KEYS keys, and `waits` for each such tile.
    step: instructions of a tile, `value` for each value that a key and its V row hold, and `end` of the block's end.
    share: the instructions its warps issue for one of them, less those that keep no other warp from the unit."""

    rows: int
    start: float
    waits: float
    step: float
    value: float
    share: float
    end: float = 0.0

    def loads(self, sizes: Sizes, parts: int, target: Target) -> Iterator[Load]:
        """The launch of the tiles, and the one that folds the `parts` key ranges of a row.

        A causal block reads three quarters of the longest one's keys, as the unit with the most rows does."""
        steps, part = ceildiv(ceildiv(sizes.keys, CORE_KEYS), parts), 0.75 if sizes.causal else 1.0
        chain = self.end + steps * (self.step + self.value * (sizes.features + sizes.values))
        yield Load(
            blocks=ceildiv(sizes.rows, self.rows) * parts * sizes.stacks,
            waits=self.start + self.waits * steps,
            chain=chain,
            issued=part * self.share * chain,
            moved=part * steps * CORE_KEYS * sizes.key_bytes,
            held=sizes.held,
            stacks=sizes.stacks,
        )
        yield from folds(sizes, parts, target)


CORES = Tiles(rows=CORE_ROWS, start=35.4, waits=0.0955, step=203.0, value=9.52, share=0.638)
"""Apple's tiles on the matrix cores."""
LANES = Tiles(rows=CORE_ROWS, start=24.6, waits=17.4, step=51.4, value=24.4, share=1.18)
"""Apple's tiles on the lanes of a SIMD-group."""
WARPS = Tiles(rows=BLOCK_ROWS, start=43.9, waits=1.29, step=35.6, value=1.98, share=13.8, end=780.0)
"""NVIDIA's tiles."""


@lru_cache(maxsize=1024)
def fastest_parts(sizes: Sizes, tiles: Tiles, target: Target, units: int) -> tuple[float, int]:
    """The least seconds that the tiles take on `units` of a target, and their key ranges."""
    pace = Pace.of(target.arch)
    most = max(min(MOST_PARTS, MAX_WORKSPACE // sizes.workspace(1), sizes.keys // CORE_KEYS), 1)
    ways = (1 << power for power in range(most.bit_length()))
    return min((seconds(tiles.loads(sizes, parts, target), pace, units), parts) for parts in ways)


@value
class UnitLaw:
    """What NVIDIA's tiles cost, counted in keys of one block at the full rate of a unit.

    A unit runs BUSY blocks or more at its full rate, and one alone at 1 / BUSY of it. Memory hands it the keys and
    values of a head in the time READS blocks take over them. A split adds a launch, worth SPLIT keys, and a merge,
    worth MERGE for each block a unit runs."""

    busy: float = 2.5
    reads: float = 2.0
    split: int = 450
    merge: int = 200

    def ranges(self, q: Tensor, k: Tensor, v: Tensor, *, causal: bool) -> int:
        """The power of two of key ranges, up to 64, that takes the least time.

        The last blocks of a unit end half a block late, and a causal block holds three quarters of the longest one's
        keys, as both were fitted."""
        batch, heads, rows, _ = q.shape
        keys = min(rows, k.shape[2]) if causal else k.shape[2]
        stacks = batch * heads / (q.device.adapter.limits.compute_units or 1)
        load = stacks * ceildiv(rows, BLOCK_ROWS)
        room = MAX_WORKSPACE // (4 * batch * heads * rows * (v.shape[3] + 2))
        most = max(min(64, room, keys // (2 * CORE_KEYS)), 1)

        def cost(parts: int) -> float:
            blocks = parts * load * (0.75 if causal else 1.0)
            tiles = max(ceil(blocks), blocks + 0.5, self.busy) * keys / parts
            merged = self.split + self.merge * parts * load if parts > 1 else 0.0
            return max(tiles, self.reads * stacks * keys) + merged

        return min((1 << power for power in range(most.bit_length())), key=cost)


def adds_in_half(q: Tensor, keys: int) -> bool:
    """Whether a key tile's products add in float16, at twice the rate of float32 on these cards."""
    routine = (
        NumericContract(reproducibility=current_settings().numerics.reproducibility).reduction_order
        is ReductionOrder.ROUTINE
    )
    return routine and q.dtype is f16 and keys >= HALF_KEYS and q.device.target.arch in HALF_RATE


def aligned_panel(x: Tensor) -> bool:
    """Whether every row of `x` is 16-byte vectors on their own boundaries, as a staging copy reads them."""
    return (
        0 < x.shape[-1] <= WIDEST
        and x.shape[-1] % 16 == 0
        and x.strides[-1] == 2
        and (x.view.base_mod_16 + x.view.byte_offset) % 16 == 0
        and all(s % 16 == 0 for s in x.strides[:-1])
    )


def core_mma(q: Tensor, k: Tensor, v: Tensor, out: Tensor, *, causal: bool, parts: int | None = None) -> None:
    """Launch Apple's tiles, a SIMD-group a block, and a fold of their key ranges where a row has several."""
    start = perf_counter_ns()
    if not fits(q, k, v):
        raise Declined("Apple's tiles take rows of up to 128 adjacent float16, bfloat16 or float32 values")
    batch, heads, rows, width = q.shape
    cuts = parts or priced_parts(q, k, v, causal=causal)[1]
    count = ceildiv(rows, CORE_ROWS) * cuts * heads * batch
    launch = Blocks(min(count, LINE), ceildiv(count, LINE), threads=q.device.target.warp_size)
    steps = tuple(x.strides[2] // x.strides[3] for x in (q, k, v))
    flags = {"packed": steps == (width, width, v.shape[3]), "causal": causal}
    plan = Plan(
        algorithm=REGISTERS,
        policy=PRICED,
        kernel=core_tiles,
        launch=launch,
        parts=cuts,
        pinned=parts is not None,
        causal=causal,
        facts=(("accumulator", "f32"), ("block_rows", CORE_ROWS), ("key_tile", CORE_KEYS)),
        merge=fold_grid(out, cuts),
    )
    with plan.decided(start, (q, k, v), out):
        ranges, scales = partial_states(out, cuts), (width**-0.5, LIFT if v.dtype is f16 else 0.0)
        core_tiles(q, k, v, *ranges, *scales, cuts, *steps, width, v.shape[3], CORE_KEYS, **flags, launch=launch)
        fold((q, k, v), ranges, out, causal=causal)


def fits(q: Tensor, k: Tensor, v: Tensor) -> bool:
    """Whether the target's tile takes a call of up to 128 features and columns.

    NVIDIA's takes half types and stages K and V in vectors of 16 aligned bytes. Apple's takes float32 too and reads
    the adjacent elements of a row where they lie."""
    if isinstance(q.device.target, Apple):
        size = v.view.itemsize
        dense = all(x.strides[-1] == size and x.strides[2] >= 0 for x in (q, k, v))
        return (v.dtype in MMA or v.dtype is f32) and max(k.shape[3], v.shape[3]) <= WIDEST and dense
    return isinstance(q.device.target, NV) and v.dtype in MMA and aligned_panel(k) and aligned_panel(v)


def priced_parts(q: Tensor, k: Tensor, v: Tensor, *, causal: bool) -> tuple[float, int]:
    """The least seconds that the tiles of the target take on a call, and their key ranges."""
    device, target = q.device, q.device.target
    lanes = CORES if takes_whole_tiles(target, v.dtype) else LANES
    tiles, units = WARPS if isinstance(target, NV) else lanes, device.adapter.limits.compute_units or 1
    return fastest_parts(Sizes.of(q, k, v, causal=causal), tiles, target, units)


def register_mma(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    *,
    causal: bool,
    parts: int | None = None,
    total: type[fp] | None = None,
) -> None:
    """Launch NVIDIA's tiles, and a fold of their key ranges where a row has several.

    total: the type a key tile's products add in, the device's rule where None."""
    start = perf_counter_ns()
    if not fits(q, k, v):
        raise Declined("register tiles take half types and 16-byte aligned rows of up to 128 values, in 16s")
    batch, heads, rows, width = q.shape
    columns = v.shape[3]
    pinned, ruled = (parts, total) != (None, None), keeps_rules(q.device.target)
    measured = UnitLaw().ranges(q, k, v, causal=causal) if ruled else priced_parts(q, k, v, causal=causal)[1]
    parts = parts or measured
    half = adds_in_half(q, k.shape[2]) if total is None else total is f16
    span = 64 if width + columns <= WIDEST else 32
    launch = Blocks(ceildiv(rows, BLOCK_ROWS) * parts * heads * batch, threads=2 * BLOCK_ROWS)
    plan = Plan(
        algorithm=REGISTERS,
        policy="the key ranges that take the least time" if ruled else PRICED,
        kernel=register_tiles,
        launch=launch,
        parts=parts,
        pinned=pinned,
        causal=causal,
        facts=(
            ("accumulator", "f16 in a key tile, f32 across tiles" if half else "f32"),
            ("block_rows", BLOCK_ROWS),
            ("key_tile", span),
            ("shared_bytes", 4 * span * (width + columns)),
        ),
        merge=fold_grid(out, parts),
    )
    with plan.decided(start, (q, k, v), out):
        ranges = partial_states(out, parts)
        lift = LIFT if v.dtype is f16 and not half else 0.0
        static = (MMA[v.dtype], width, columns, span, half, causal)
        register_tiles(q, k, v, *ranges, width**-0.5, lift, parts, *static, launch=launch)
        fold((q, k, v), ranges, out, causal=causal)
