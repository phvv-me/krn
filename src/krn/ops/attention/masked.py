"""Attention over the keys that a mask lists, with functions that admit keys and change scores: which kernel runs."""

from collections.abc import Callable
from dataclasses import replace
from time import perf_counter_ns

from ... import Blocks, Kernel, Tensor
from ..._internals.arithmetic import ceildiv
from ..._internals.dataclass import node
from ...facts.targets import CPU, Apple, Feature, Target
from ...la.sparse import Bsr, Coo, Csr, Ell, PackedRows
from ...la.sparse.rows import common_rows, longest_row
from ...lang.nv.fragments import MMA, Fused
from ...runtime.words import as_words, word_access
from ...types import bf16, f16, f32, u32
from .. import modifiers
from ..held import chosen, held
from ..modifiers import Function, Modifier
from ..row_schedule import RowWork, Split, partition_rows, spare_warps
from ..tiles import grid_limits
from .call import attention, checked_output
from .constants import LINE, WIDEST_ROW, WORD
from .grouped import grouped_panels
from .panels import shared_panels
from .scatter import scatter_rows
from .sizes import Sizes
from .sparse import causal as causal_keys
from .sparse import key_tiles, lane_keys, online, parallel, unchanged, visible
from .stream import AllKeys, score_panels
from .striped import fastest_stripes, keeps_rules
from .stripes import listed_rows

APPLE_SPLIT = 4
"""How many times fewer slots split a row's tiles on Apple, whose cores keep more SIMD-groups busy (2026-12-23)."""
NARROW = 65, 128
WIDE = 769, 1024
"""The feature widths whose schedules were measured apart."""


@node
class Cut:
    """A kernel, its launch, and what follows the operands among its arguments.

    words: whether K and V are read by 8 bytes. plain: whether the kernel takes no functions."""

    kernel: Kernel[..., None]
    launch: Blocks | None
    sizes: tuple[int | bool | Tensor | Fused | None, ...]
    words: bool = False
    plain: bool = False


@node
class Call:
    """The operands of one call and what its rules read of them, without touching a device buffer."""

    q: Tensor
    k: Tensor
    v: Tensor
    rows: PackedRows | None
    work: RowWork
    masked: bool = False
    modified: bool = False

    @property
    def arch(self) -> str:
        """The architecture whose measured rules the call follows."""
        return self.target.rules("attention")

    @property
    def common(self) -> int:
        """Adjacent rows the packing found to hold the same keys."""
        return common_rows(self.rows)

    @property
    def cooperate(self) -> bool:
        """Whether the lanes of a warp look for the ends of a row together."""
        return isinstance(self.rows, Coo) and self.work.uneven and self.cooperative and self.warp == 32

    @property
    def cooperative(self) -> bool:
        """Whether the lanes of a warp can work on one row."""
        return not isinstance(self.target, CPU) and self.target.has(Feature.WARP_SHUFFLE)

    @property
    def half(self) -> bool:
        return self.q.dtype in (f16, bf16)

    @property
    def interleaved(self) -> bool:
        return isinstance(self.rows, Ell)

    @property
    def launched(self) -> int:
        """Rows of every batch and head."""
        batches, heads, rows, _ = self.q.shape
        return batches * heads * rows

    @property
    def listed(self) -> bool:
        """Whether a tile of the keys of a row can be read in any order."""
        blocked = isinstance(self.rows, Bsr) and self.rows.values.shape[0] > 2**32 - 1
        return isinstance(self.rows, Csr | Coo | Bsr | Ell) and not blocked

    @property
    def padding(self) -> int:
        """Percent of the four-key strips that hold no key."""
        return int(self.rows.empty_strips_percent) if isinstance(self.rows, Bsr | Ell) else 0

    @property
    def room(self) -> float:
        """Warps the device keeps busy for each row, 0 where it does not report its compute units."""
        return spare_warps(self.units, self.launched)

    @property
    def shortest(self) -> int:
        """Slots from which a row takes a warp: a thread does where many short rows wait for one."""
        return 8 if 0 < 8 * self.room < 1 else 1

    @property
    def side(self) -> int:
        """Rows of a stored block, 1 where every row lists its own keys."""
        return int(self.rows.block) or 1 if isinstance(self.rows, Bsr) else 1

    @property
    def target(self) -> Target:
        return self.q.device.target

    @property
    def units(self) -> int:
        return self.q.device.adapter.limits.compute_units or 0

    @property
    def values(self) -> int:
        """Features of a value."""
        return self.v.shape[3]

    @property
    def warp(self) -> int:
        return self.target.warp_size

    @property
    def widest(self) -> int:
        return max(self.width, self.values)

    @property
    def width(self) -> int:
        """Features of a query and a key."""
        return self.q.shape[3]

    def blocks(self, threads: int, *, height: int = 1, panels: int = 1) -> Blocks:
        """`panels` blocks for every `height` query rows of each head."""
        batches, heads, rows, _ = self.q.shape
        return Blocks(rows // height * panels, heads, batches, threads=threads)

    def shares(self, height: int, most: int) -> bool:
        """Whether whole groups of `height` rows list the same keys, up to `most` of them."""
        side = self.side
        aligned = max(side, height) % min(side, height) == 0
        return self.work.extent <= most and max(side, self.common) >= height and not self.work.rows % height and aligned

    def spans(self, widths: tuple[int, int]) -> bool:
        """Whether queries, keys and values all hold from the first to the second number of features."""
        return widths[0] <= min(self.width, self.values) and self.widest <= widths[1]


def attn[S, M](
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: PackedRows | Function[M] | None = None,
    causal: bool = False,
    score_mod: Function[S] | None = None,
    mask_mod: Function[M] | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Attend over [..., sequence, features], each query over the keys that `mask` lists and the functions admit.

    `mask_mod(batch, head, query, key)` admits a key, and `score_mod(score, batch, head, query, key)` changes a score.
    A function as `mask` is a `mask_mod`. A bias, a table or another scale is a function that reads it. A query with no
    keys gives 0. The result goes into `out` when it is given."""
    if causal is False and score_mod is mask_mod is out is None and isinstance(mask, PackedRows):
        return _attended(q, k, v, mask)
    if mask is not None and not isinstance(mask, PackedRows):
        if mask_mod is not None:
            raise TypeError("pass a predicate as mask or mask_mod, not both")
        mask_mod, mask = mask, None
    if mask is score_mod is mask_mod is None:
        if out is not None:
            attention(_four(q), _four(k), _four(v), causal=causal, out=_four(out))
            return out
        result = attention(_four(q), _four(k), _four(v), causal=causal)
        return result if len(q.shape) == 4 else result.reshape(*result.shape[4 - len(q.shape) :])
    score = None if score_mod is None else modifiers.bind(score_mod)
    keeps = None if mask_mod is None else modifiers.bind(mask_mod)
    return _attended(q, k, v, mask, causal, score, keeps, out)


@held
def _attended[S, M](
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: PackedRows | None,
    causal: bool = False,
    score_mod: Modifier[S] | None = None,
    mask_mod: Modifier[M] | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Run the kernel that `_cut` picks."""
    rank = len(q.shape)
    if (
        rank not in (2, 3, 4)
        or len(k.shape) != rank
        or len(v.shape) != rank
        or len((q if out is None else out).shape) != rank
    ):
        raise ValueError("attn needs Q, K, V and `out` of the same rank (2, 3 or 4)")
    start = perf_counter_ns()
    q, k, v = _four(q), _four(k), _four(v)
    into = checked_output(q, k, v, out=None if out is None else _four(out))
    batches, heads, count, width = q.shape
    keys = k.shape[2]
    if mask is not None and (int(mask.rows), int(mask.columns)) != (count, keys):
        raise ValueError(f"attention mask must have shape {(count, keys)}")
    slots, longest = (mask.values.shape[0], longest_row(mask)) if mask is not None else (count * keys, keys)
    masked = causal or mask_mod is not None
    call = Call(q, k, v, mask, RowWork(count, slots, longest), masked, masked or score_mod is not None)
    cut = _cut(call)
    triangular = causal and mask_mod is not None
    functions = score_mod or unchanged, mask_mod or (causal_keys if causal else visible), triangular
    operands = (q, k, v) if mask is None else (q, k, v, mask)
    with chosen(start, "attention", "online", cut.kernel, into, operands, cut.launch):
        if batches * heads * count:
            cut.kernel(
                q,
                as_words(k) if cut.words else k,
                as_words(v) if cut.words else v,
                AllKeys(columns=u32(keys)) if mask is None else mask,
                into,
                width**-0.5,
                *(() if cut.plain else functions),
                *cut.sizes,
                launch=cut.launch,
            )
    if out is not None:
        return out
    return into if rank == 4 else into.reshape(*into.shape[4 - rank :])


def _four(x: Tensor) -> Tensor:
    return x if len(x.shape) == 4 else x.reshape(*(1,) * (4 - len(x.shape)), *x.shape)


def _cut(call: Call) -> Cut:
    """The way that the measured numbers of the device price lowest, else the first rule that holds."""
    if priced := _priced(call):
        return priced
    return next(cut for rule in _RULES if (cut := rule(call)) is not None)


def _priced(call: Call) -> Cut | None:
    """The cheapest cut of the row kernel, None for too many rows, too wide ones or a device with rules."""
    lines = grid_limits(call.q.device.adapter.limits.max_grid)[1]
    if keeps_rules(call.target) or call.widest > WIDEST_ROW or call.launched > LINE * lines:
        return None
    sizes = Sizes.of(call.q, call.k, call.v, work=call.work if call.rows is not None else None)
    way = fastest_stripes(sizes, call.target, call.units or 1)[1]
    words = (as_words(call.k), as_words(call.v)) if way.words else (None, None)
    split = way.groups, way.lanes, way.depth, way.unit, way.window(call.work.extent, call.warp)
    return Cut(listed_rows, way.grid(call.launched), (*words, call.width, call.values, *split, call.cooperate))


def _matrix(call: Call) -> Cut | None:
    """Eight queries share a transposed product of 16 keys on the matrix unit."""
    if call.arch not in ("sm_86", "sm_120a") or not call.half or not call.listed:
        return None
    if not call.spans((64 if call.arch == "sm_120a" else 66, 128)) or call.width % 2 or call.values % 2:
        return None
    if (
        call.side not in (1, 2, 4, 8, 16)
        or call.work.rows % 8
        or call.common < 8
        or not call.work.reaches(256)
        or call.padding >= 50
    ):
        return None
    panels = ceildiv(call.width, 16), ceildiv(call.values, 16)
    spills = call.interleaved and call.arch == "sm_86" and call.q.dtype is f16 and panels == (7, 7)
    skips = call.masked or (call.padding >= 33 and not spills)
    sizes = 8, *panels, call.side, MMA[call.q.dtype], 8, call.interleaved, skips
    return Cut(shared_panels, call.blocks(8 * 32, height=8), sizes)


def _scatter(call: Call) -> Cut | None:
    """Eight queries with the same keys read each key once and hold a warp's scores in registers."""
    if not call.listed or call.half or call.arch not in ("sm_86", "sm_120a") or not call.spans(NARROW):
        return None
    if call.work.extent != 256 or call.work.uneven or call.padding or call.modified or not call.shares(8, 256):
        return None
    sizes = 8, ceildiv(call.width, 32), ceildiv(call.values, 32), 8, call.side, call.interleaved
    return Cut(scatter_rows, call.blocks(8 * 32, height=8), sizes, plain=True)


def _vector(call: Call) -> Cut | None:
    """One key a lane, of up to 24 features or 32 on Apple. Without a spare warp a block takes four whole rows."""
    most = call.warp if isinstance(call.target, Apple) else 3 * call.warp // 4
    if not call.cooperative or call.widest > most or call.work.extent < call.shortest:
        return None
    lanes = partition_rows(call.target, call.work, Split(call.warp, call.room))
    parts = max(1, lanes // call.warp)
    height = 4 if parts == 1 and 0 < call.room <= 1 and not call.work.rows % 4 else 1
    sizes = call.width, call.values, parts, height, call.cooperate
    return Cut(lane_keys, call.blocks(height * lanes, height=height), sizes)


def _band(call: Call) -> Cut | None:
    """Rows of 65 to 128 float32 features, or filtered ones of 769 to 1,024 halves, whose live keys a ballot finds."""
    if not call.listed or call.arch not in ("sm_86", "sm_120a") or call.work.extent < 256:
        return None
    ampere = call.arch == "sm_86"
    if call.half:
        return _window(call, 1, 4, compact=True) if call.masked and call.spans(WIDE) else None
    if not call.spans(NARROW):
        return None
    if call.masked:
        return _window(call, 4, 2, groups=4) if ampere else _window(call, 4, 4)
    return _window(call, 2, 2, groups=4 if ampere else 2)


def _shared(call: Call) -> Cut | None:
    """One score tile for adjacent queries of 769 to 1,024 features with the same keys."""
    policy = call.target.measured("attention", _QUERY_GROUPS)
    if not call.listed or call.masked or policy is None or policy.panel is None or not call.spans(WIDE):
        return None
    group = policy.panel
    if not call.half and call.work.extent > group.warps * call.warp:
        group = _LONG_PANEL
    if call.work.extent < (128 if call.half else 64) or call.launched // group.height < call.units:
        return None
    return group.cut(call) if call.shares(group.height, group.warps * call.warp) else None


def _wide(call: Call) -> Cut | None:
    """A schedule for one query of 769 to 1,024 features over at least 128 keys."""
    policy = call.target.measured("attention", _QUERY_GROUPS)
    if not call.listed or policy is None or not (policy.panel or policy.wide):
        return None
    if not call.spans(WIDE) or not call.work.reaches(128):
        return None
    blackwell, stored = call.arch == "sm_120a", isinstance(call.rows, Bsr)
    if call.half:
        return _window(call, 2, 4) if call.work.extent >= 256 else None
    if call.masked:
        return _window(call, 2, 2 if call.arch == "sm_86" else 4)
    if stored and call.padding >= (33 if blackwell else 40):
        return _window(call, 1, 8) if blackwell else _window(call, 2, 2)
    if int(call.room) > 4 or (stored and policy.panel is None):
        return None
    sizes = 2, ceildiv(call.width, call.warp), ceildiv(call.values, 2 * call.warp), 4, not stored, 1, 1, 0
    return Cut(score_panels, call.blocks(2 * call.warp), sizes)


def _halves(call: Call) -> Cut | None:
    """Skip empty strips or split independent rows of 65 to 128 half features."""
    if not call.listed or not call.half or not call.spans(NARROW) or call.arch not in ("sm_86", "sm_120a"):
        return None
    independent = isinstance(call.rows, Csr | Coo | Ell) and call.common != 8
    splits = call.arch == "sm_86" or not call.interleaved
    if not call.work.reaches(256) or not (call.padding >= 33 or call.work.uneven or independent or splits):
        return None
    pairs = call.arch == "sm_120a" and isinstance(call.rows, Csr | Ell)
    return _window(call, 2, 2, groups=2 if pairs else 4)


def _scores(call: Call) -> Cut | None:
    """Share the scores of a row past 1,024 features across bounded panels of its values."""
    if not call.listed or call.warp != 32 or call.widest <= 32 * call.warp or call.values <= 2 * call.warp:
        return None
    if (policy := call.target.measured("attention", _QUERY_GROUPS)) is None:
        return _independent(call)
    threads, peers = 8 * call.warp, max(call.side, call.common)
    streams = not policy.stream_limit or call.widest <= policy.stream_limit * threads
    group = policy.stream if peers >= policy.stream.height and streams else policy.base
    if peers < group.height:
        group = replace(group, height=2)
    narrowest = min(call.width, call.values)
    if narrowest <= 4 * threads or not call.shares(group.height, group.warps * call.warp):
        return _independent(call)
    if group.dot_keys == 1 and call.arch == "gfx1201" and not call.half and narrowest > 40 * threads:
        group = replace(group, columns=20)
    if group.dot_keys == 1 and call.arch == "sm_120a" and call.width > 40 * threads:
        group = replace(group, step=16)
    return group.cut(call)


def _independent(call: Call) -> Cut:
    """The score cache and the value panels of one query."""
    extent, threads = call.work.extent, 8 * call.warp
    preloads = call.width <= 4 * call.warp
    step = (1 if call.interleaved else 4) if call.arch == "sm_86" else 8
    columns, unroll = 40, 4 if call.values <= threads * 8 else 1
    resident = _RESIDENT_PANELS.get((call.arch, call.q.dtype))
    if resident and call.values > threads * resident.threshold and ceildiv(extent, threads) == 1:
        columns, unroll, step = resident.columns, resident.keys, resident.step
        if call.arch == "sm_120a" and isinstance(call.rows, Csr | Coo):
            step = 16
    panels = ceildiv(call.values, threads * columns)
    retained = ceildiv(extent, threads) if panels > 1 and extent <= 4 * threads else 0
    preload = (call.arch == "sm_86" and call.interleaved) or (call.arch == "apple_m4" and not preloads)
    depth, each = ceildiv(call.width, call.warp) if preloads else 0, ceildiv(call.values, threads * panels)
    sizes = 8, depth, each, unroll, preload, panels, 1 if preloads else step, retained
    return Cut(score_panels, call.blocks(threads, panels=1 if retained else panels), sizes)


def _tiles(call: Call) -> Cut:
    """Two or four keys an update where a row's keys can be read in any order, else a stream of them."""
    stripes = ceildiv(call.widest, call.warp)
    tiled = call.cooperative and stripes <= 32 and (call.rows is None or call.listed)
    keys = 1 if not tiled else 2 if stripes > 4 else 4
    merged = 4 * (call.warp * ceildiv(call.values, call.warp) + 2)
    early = APPLE_SPLIT if keys > 1 and isinstance(call.target, Apple) else 1
    most = call.warp if isinstance(call.target, Apple) else 3 * call.warp // 4
    split = Split(keys, early * call.room, call.target.shared_bytes // merged)
    lanes = partition_rows(call.target, call.work, split, threshold=call.shortest if call.widest <= most else 0)
    if lanes == 1:
        return Cut(online, None, (call.values,))
    launch, parts = call.blocks(lanes), max(1, lanes // call.warp)
    if keys == 1:
        return Cut(parallel, launch, (call.values, parts, call.width == call.warp))
    depth, columns = ceildiv(call.width, call.warp), ceildiv(call.values, call.warp)
    cooperate = call.cooperate and call.arch == "apple_m4"
    return Cut(key_tiles, launch, (parts, keys, depth, columns, 1, 0, 0, 1, 1, 0, cooperate))


_RULES: tuple[Callable[[Call], Cut | None], ...] = (
    _matrix,
    _scatter,
    _vector,
    _band,
    _shared,
    _wide,
    _halves,
    _scores,
    _tiles,
)


def _window(call: Call, keys: int, warps: int, *, groups: int = 1, compact: bool = False) -> Cut:
    """A warp votes on its next slots before it loads their keys and values, in `groups` groups of `keys` keys each.

    compact: whether it then takes the live ones one after the other. Halves whose rows are whole words are read by 8
    bytes where that was faster."""
    blackwell, rows, words = call.arch == "sm_120a", call.rows, False
    if compact:
        if call.half and blackwell and isinstance(rows, Coo):
            words = _aligned(call)
            warps = warps if words else 8
    elif call.half and groups == 1:
        words = blackwell and _aligned(call)
    elif call.half:
        narrow = call.widest < 96 and isinstance(rows, Csr if blackwell else Ell)
        words = not narrow and _aligned(call)
        if words and groups == 2:
            alone = isinstance(rows, Csr) and call.common == 1 and not call.work.uneven and not call.modified
            warps, keys = (4, 4) if call.interleaved or alone else (2, 8) if isinstance(rows, Csr) else (2, 4)
    unit, lanes = WORD if words else 1, call.warp // groups
    depth, columns = (ceildiv(each, lanes * unit) * unit for each in (call.width, call.values))
    sizes = warps, keys, depth, columns, 1, 0, keys * groups, groups, unit, int(compact), False
    return Cut(key_tiles, call.blocks(warps * call.warp), sizes, words=words)


def _aligned(call: Call) -> bool:
    """Whether every row of K and V is whole words that 32 bits can index."""
    return all(word_access(x) == "aligned" and x.view.span_bytes // 8 <= 0xFFFFFFFF for x in (call.k, call.v))


@node
class _Resident:
    """The value columns a thread holds, its keys and its features a step, where one key tile covers the row.

    They hold from `threshold` value features a thread on."""

    threshold: int
    columns: int
    keys: int
    step: int


_RESIDENT_PANELS: dict[tuple[str, type], _Resident] = {
    **{("gfx1201", dtype): _Resident(10, 10, 2, 8) for dtype in (f16, bf16)},
    **{("sm_86", dtype): _Resident(20, 20, 1, 4) for dtype in (f16, bf16)},
    **{("sm_120a", dtype): _Resident(40, 20, 2, 8) for dtype in (f16, bf16)},
    ("sm_120a", f32): _Resident(40, 20, 2, 16),
}


@node
class _QueryGroup:
    """`height` queries that share each streamed key, and the value columns a thread holds of each."""

    height: int
    columns: int
    step: int
    unroll: int = 1
    dot_keys: int = 1
    warps: int = 8
    peer_filter: bool = False

    def cut(self, call: Call) -> Cut:
        threads = self.warps * call.warp
        panels = ceildiv(call.values, threads * self.columns)
        skips = int(self.peer_filter or (call.masked and self.dot_keys > 1))
        shape = self.warps, ceildiv(call.values, threads * panels), panels, self.step, self.height, call.side
        cooperate = call.cooperate and call.arch == "apple_m4"
        sizes = *shape, call.interleaved, self.unroll, self.dot_keys, skips, cooperate
        return Cut(grouped_panels, call.blocks(threads, height=self.height), sizes)


@node
class _QueryPolicy:
    """The groups for rows past 1,024 features, streamed or not, and for a single panel of 769 to 1,024."""

    base: _QueryGroup
    stream: _QueryGroup
    panel: _QueryGroup | None = None
    stream_limit: int = 0
    wide: bool = False


_NV_PANEL = _QueryGroup(8, 4, 4, 2)
_LONG_PANEL = _QueryGroup(8, 2, 4, dot_keys=4, warps=16, peer_filter=True)
_BLACKWELL = _QueryPolicy(_QueryGroup(2, 20, 4), _QueryGroup(8, 8, 4, dot_keys=4), _NV_PANEL)
_AMPERE = _QueryPolicy(_QueryGroup(4, 10, 4), _QueryGroup(4, 8, 4, dot_keys=4), _NV_PANEL, stream_limit=40)
_QUERY_GROUPS = {
    "sm_86": _AMPERE,
    "sm_90a": replace(_AMPERE, panel=None, wide=True),
    "sm_110a": _BLACKWELL,
    "sm_120a": _BLACKWELL,
    "gfx1201": _QueryPolicy(_QueryGroup(4, 10, 4), _QueryGroup(8, 8, 4, dot_keys=8)),
    "apple_m4": _QueryPolicy(_QueryGroup(2, 20, 4), _QueryGroup(8, 8, 4, dot_keys=8)),
}
