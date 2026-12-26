"""Attention with a block a query row, or a range of its keys: the ways to cut a call and what they cost."""

from collections.abc import Iterator
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import log2, prod
from operator import itemgetter
from time import perf_counter_ns

from ... import Blocks, Kernel, Tensor
from ..._internals.arithmetic import ceildiv
from ..._internals.dataclass import value
from ...facts.targets import NV, Apple, Target
from ...hw.pace import Pace
from ...runtime.words import as_words
from ..candidates import Declined
from ..price import Load, seconds
from ..tiles import grid_limits
from .constants import LINE, MAX_WORKSPACE, RULED, WIDEST_ROW, WORD
from .plan import PRICED, Plan
from .sizes import Sizes
from .split import Ranges, partial_states
from .stripes import join_ranges, stripe_rows

LANE_VALUES = 32
MASK_BYTES = 8
MOST_KEYS = 8
MOST_PARTS = 64
SHARES = (1, 2, 4, 8)
WARPS = (1, 4, 16)

START, WAITS = 46.0, 0.27
STEP, KEY, LISTED = 113.0, 2.48, 14.3
VALUE, ROUND = 2.05, 10.0
JOIN, MERGE = 10.2, 9.53


@value
class Stripes:
    """How the row kernels attend a call: the groups of `lanes` lanes of a block, the keys one takes a step, the key
    ranges of a row, and whether a lane reads K and V by 8 bytes.

    START and WAITS are the reads a warp waits for before its first step and in each. The others are instructions: of
    a step, of each of its keys, of finding a key in a mask, of each value a lane holds, of each round that adds a score
    over a group, and of the end of a block. They were fitted once and are the same for every device, whose own
    numbers turn them into time."""

    groups: int
    lanes: int
    depth: int
    parts: int = 1
    words: bool = False

    @property
    def unit(self) -> int:
        """The adjacent values that a lane reads at once."""
        return WORD if self.words else 1

    @classmethod
    def folding(cls, parts: int, values: int, lanes: int) -> Stripes:
        """How `join_ranges` folds `parts` ranges of a row of `values`."""
        groups, each = max(1, min(8, parts // 8)), ceildiv(values, lanes)
        depth = min(max(LANE_VALUES // each, 1), MOST_KEYS, ceildiv(parts, groups))
        return cls(groups=groups, lanes=lanes, depth=depth)

    @classmethod
    def splits(cls, sizes: Sizes, target: Target) -> Iterator[Stripes]:
        """The splits of a block into groups, whose lanes hold up to LANE_VALUES values of K and of V.

        Several groups meet in the shared memory of the block."""
        widest = max(sizes.features, sizes.values)
        for share, warps in product(SHARES, WARPS):
            lanes, groups = max(target.warp_size // share, 1), warps * share
            words = sizes.words and lanes * (WORD - 1) < widest
            held = cls(groups=groups, lanes=lanes, depth=1, words=words).holds(widest)
            if held <= LANE_VALUES and (groups == 1 or 4 * groups * (lanes * held + 2) <= target.shared_bytes):
                yield cls(
                    groups=groups, lanes=lanes, depth=min(max(LANE_VALUES // held, 1), MOST_KEYS, lanes), words=words
                )

    @classmethod
    def ways(cls, sizes: Sizes, target: Target) -> Iterator[Stripes]:
        """The ways of a call: each split over whole rows, or over key ranges that a second launch folds.

        A range has keys for each group of its block, and only a dense call has several."""
        powers = range(1 if sizes.listed else MOST_PARTS.bit_length())
        for split, power in product(cls.splits(sizes, target), powers):
            way = replace(split, parts=1 << power)
            reached = 2 * sizes.longest >= way.parts * way.groups * way.depth
            if (way.parts, way.groups) == (1, 1) or (reached and sizes.workspace(way.parts) <= MAX_WORKSPACE):
                yield way

    def grid(self, rows: int) -> Blocks:
        """The blocks of `rows` query rows, in lines of LINE, since an M5 Ultra shares one long line unevenly."""
        count = rows * self.parts
        return Blocks(min(count, LINE), ceildiv(count, LINE), threads=self.groups * self.lanes)

    def holds(self, count: int) -> int:
        """The values a lane holds of a row of `count`."""
        return ceildiv(count, self.unit * self.lanes) * self.unit

    def load(self, sizes: Sizes, target: Target) -> Load:
        """What the launch of the rows asks, whose slowest block has the longest of them."""
        threads, held = self.groups * self.lanes, self.holds(sizes.features) + self.holds(sizes.values)
        rounds = 0 if target.sums_warp and self.lanes == target.warp_size else log2(self.lanes)
        step = STEP + self.depth * (KEY + LISTED * sizes.listed + VALUE * held + ROUND * rounds)
        merge = JOIN + MERGE * self.groups * ceildiv(sizes.values, threads) if self.groups > 1 else 0
        turn = self.parts * self.groups * self.depth
        steps, most = ceildiv(sizes.slots, turn), ceildiv(sizes.longest, turn)
        return Load(
            blocks=sizes.blocks * self.parts,
            waits=START + WAITS * most,
            chain=most * step + merge,
            issued=ceildiv(threads, target.warp_size) * (steps * step + merge),
            moved=ceildiv(sizes.slots, self.parts) * self.taken(sizes, target),
            held=sizes.held,
            stacks=sizes.stacks,
        )

    def loads(self, sizes: Sizes, target: Target) -> Iterator[Load]:
        """The launch of the rows, and the one that folds their ranges."""
        yield self.load(sizes, target)
        yield from folds(sizes, self.parts, target)

    def taken(self, sizes: Sizes, target: Target) -> int:
        """The bytes of a unit's reads that a key takes."""
        loads = (self.holds(sizes.features) + self.holds(sizes.values)) // self.unit
        each = ceildiv(self.lanes * self.unit * sizes.itemsize, target.load_bytes) * target.load_bytes
        return loads * each + MASK_BYTES * sizes.listed

    def window(self, longest: int, warp: int) -> int:
        """The slots of a masked row that a warp looks up at once, in whole steps.

        They are few enough that each warp of a block gets some."""
        step, warps = warp // self.lanes * self.depth, max(self.groups * self.lanes // warp, 1)
        return min(max(longest // (warps * step), 1), warp // step) * step


@lru_cache(maxsize=1024)
def fastest_stripes(sizes: Sizes, target: Target, units: int) -> tuple[float, Stripes]:
    """The least seconds that a way of the call takes on `units` of a target, and that way."""
    pace = Pace.of(target.arch)
    priced = ((seconds(way.loads(sizes, target), pace, units), way) for way in Stripes.ways(sizes, target))
    return min(priced, key=itemgetter(0))


def folds(sizes: Sizes, parts: int, target: Target) -> Iterator[Load]:
    """What the launch asks that folds `parts` key ranges of each row, and nothing for one."""
    if parts > 1:
        ranges = Sizes(
            stacks=sizes.blocks,
            rows=1,
            keys=parts,
            features=0,
            values=sizes.values,
            itemsize=4,
            slots=parts,
            longest=parts,
        )
        yield Stripes.folding(parts, sizes.values, target.warp_size).load(ranges, target)


def fold(operands: tuple[Tensor, Tensor, Tensor], ranges: Ranges, out: Tensor, *, causal: bool = False) -> None:
    """Fold the key ranges of each output row of Q, K and V where it has several.

    A `causal` fold repairs the values that a key past the row made NaN."""
    states, stats = ranges
    if stats is not None:
        lanes = out.device.target.warp_size
        way = Stripes.folding(stats.shape[3], out.shape[3], lanes)
        static = operands[0].shape[3] ** -0.5, out.shape[3], way.groups, way.depth
        join_ranges(*operands, states, stats, out, *static, causal=causal, launch=way.grid(prod(out.shape[:3])))


def fold_grid(out: Tensor, parts: int) -> tuple[Kernel, Blocks] | None:
    """The launch of `fold` for `parts` key ranges, None for one."""
    lanes = out.device.target.warp_size
    if parts == 1:
        return None
    return join_ranges, Stripes.folding(parts, out.shape[3], lanes).grid(prod(out.shape[:3]))


def keeps_rules(target: Target) -> bool:
    """Whether rules measured on a device cut its masked rows and NVIDIA's tiles, and not the price."""
    return target.arch in RULED or not isinstance(target, NV | Apple)


def priced_way(q: Tensor, k: Tensor, v: Tensor, *, causal: bool) -> tuple[float, Stripes]:
    """The least seconds that `rows` takes on a call, and the way that takes them."""
    device = q.device
    return fastest_stripes(Sizes.of(q, k, v, causal=causal), device.target, device.adapter.limits.compute_units or 1)


def rows(q: Tensor, k: Tensor, v: Tensor, out: Tensor, *, causal: bool, way: Stripes | None = None) -> None:
    """Launch a block a query row, or a key range of it, whose ranges a second launch folds."""
    start, device = perf_counter_ns(), out.device
    width, columns = q.shape[3], v.shape[3]
    count, seen = prod(q.shape[:3]), min(q.shape[2], k.shape[2]) if causal else k.shape[2]
    if max(width, columns) > WIDEST_ROW:
        raise Declined(f"a lane holds the features of a row up to {WIDEST_ROW}")
    pinned = way is not None
    way = way or priced_way(q, k, v, causal=causal)[1]
    launch = way.grid(count)
    if ceildiv(count * way.parts, LINE) > grid_limits(device.adapter.limits.max_grid)[1]:
        raise Declined("a launch holds a block for each query row")
    plan = Plan(
        algorithm="rows",
        policy=PRICED,
        kernel=stripe_rows,
        launch=launch,
        parts=way.parts,
        pinned=pinned,
        causal=causal,
        facts=(("groups", way.groups), ("group_lanes", way.lanes), ("step_keys", way.depth)),
        merge=fold_grid(out, way.parts),
    )
    with plan.decided(start, (q, k, v), out):
        ranges = partial_states(out, way.parts)
        cut = way.parts, ceildiv(seen, way.parts)
        words = (as_words(k), as_words(v)) if way.words else (None, None)
        static = width, columns, way.groups, way.lanes, way.depth, way.unit
        stripe_rows(q, k, v, *words, *ranges, width**-0.5, *cut, *static, causal=causal, launch=launch)
        fold((q, k, v), ranges, out)
