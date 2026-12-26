from collections.abc import Iterator, Mapping
from functools import partial
from math import isqrt, prod
from typing import TYPE_CHECKING

from ... import Blocks, T
from ..._internals.arithmetic import ceildiv
from ..._internals.dataclass import value
from ...constants import TILE_SIDE
from ...facts.targets import CPU, NV, Apple, MatrixUnit, Target
from ...frontend.memory import Tensor
from ...lang.apple import mpsgraph
from ...layout import layout_of
from ...runtime.api import Device, place
from ...types.numbers.floating import bf16, f16, f32, name_of
from ..candidates import Declined
from ..constants import OWN
from ..general import General
from ..held import held
from ..product.call import matmul
from ..routes import Work, tensor_seconds
from ..tensor_copy import contiguous, copy_into
from ..tensor_scan import softmax_rows
from ..tiles import grid_limits, launches, spans, takes_whole_tiles
from .constants import DEEP, GRAPH, REGISTERS, ROW_LANES, STAGED, TILE, WIDE
from .kernels import attend, finite, joined, merge, prefill, visible
from .striped import keeps_rules, priced_way, rows
from .tiled import core_mma, fits, priced_parts, register_mma

if TYPE_CHECKING:
    from ...debug import Explanation
    from ...frontend.kernel import Kernel
    from ...runtime.api import HostArgument

type Launch = tuple[Kernel, tuple[HostArgument, ...], Blocks | None]


@held
def attention(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = False, out: Tensor | None = None) -> Tensor:
    """Scaled dot-product attention of (batch, head, sequence, width) tensors of one floating type.

    Q and K share their width. The result has Q's type and V's width, and is written to `out` when it is given. With
    `causal`, query row i reads keys 0 to i. The softmax accumulates in float32.
    """
    out = _output(q, k, v, out=out)
    if prod(out.shape[:3]):
        attended(q, k, v, out, causal=causal)
    return out


def explain_attention(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = False) -> tuple[Explanation, ...]:
    """Plan only the portable kernels. Use krn.trace() to observe dispatch."""
    out = _output(q, k, v)
    if not prod(out.shape[:3]):
        return ()
    return tuple(fn.explain(*args, launch=launch) for fn, args, launch in _fused(q, k, v, out, causal=causal))


def _costs(q: Tensor, k: Tensor, v: Tensor, out: Tensor, *, causal: bool) -> Mapping[str, float]:
    """The seconds of each body: priced for krn's rows and Apple's tiles, routed for the others.

    Tiles that do not fit the call have none, nor has the general body on Apple, which rows beat at every size timed.
    Apple's graph has none where the tiles fit: of 168 such calls an M5 Ultra made it was the fastest in 2, by 5 and 8%,
    and its price is too near the tiles' to tell (2026-12-24)."""
    unpriced = (REGISTERS, OWN) if isinstance(q.device.target, Apple) else (REGISTERS,)
    routed = tensor_seconds(q, "attended", Work.attention(q, k, v, causal=causal))
    costs = {label: cost for label, cost in routed.items() if label not in unpriced}
    if isinstance(q.device.target, NV | Apple):
        costs["rows"] = priced_way(q, k, v, causal=causal)[0]
    if isinstance(q.device.target, Apple) and fits(q, k, v):
        costs[REGISTERS] = priced_parts(q, k, v, causal=causal)[0]
        costs.pop(GRAPH, None)
    return costs


def _prefer(q: Tensor, k: Tensor, v: Tensor, out: Tensor, *, causal: bool) -> str | None:
    """NVIDIA's tiles wherever they fit, but `rows` where they cost less or a causal row sees one key."""
    target = q.device.target
    if not isinstance(target, NV):
        return None
    if causal and q.shape[2] == 1:
        return "rows"
    if not fits(q, k, v):
        return None
    ways = priced_way(q, k, v, causal=causal), priced_parts(q, k, v, causal=causal)
    return "rows" if ways[0][0] < ways[1][0] and not keeps_rules(target) else REGISTERS


@partial(General, costs=_costs, prefer=_prefer)
def attended(q: Tensor, k: Tensor, v: Tensor, out: Tensor, *, causal: bool) -> None:
    for fn, args, launch in _fused(q, k, v, out, causal=causal):
        fn(*args, launch=launch)


@attended.on(NV | Apple | CPU, label="products")
def products(q: Tensor, k: Tensor, v: Tensor, out: Tensor, *, causal: bool) -> None:
    """The stacked product Q K^T, a softmax of its rows and a product with V, in passes of query rows.

    A causal call multiplies V's finite values and attends again each output a value that is not finite reaches.
    """
    passes = list(_passes(q, k, v, out))
    b, h, _, width = q.shape
    keys, values = k.reshape(b * h, k.shape[2], width), v.reshape(b * h, k.shape[2], v.shape[3])
    clean, bad = _finite(values) if causal else (values, None)
    longest = max((stop - start for start, stop in passes), default=0)
    stored = Stored.of(out.device, v.dtype, b * h * longest, k.shape[2], v.shape[3])
    for start, stop in passes:
        part, into = _rows(q, start, stop), _rows(out, start, stop)
        stored.attend(part, keys.transpose(0, 2, 1), clean, into, start if causal else None)
        if bad is not None:
            visible(part, keys, values, bad, into, width**-0.5, start)


attended.on(NV | Apple)(rows)
attended.on(Apple[9], label=REGISTERS)(core_mma)
attended.on(NV[80], label=REGISTERS)(register_mma)


@attended.on(Apple, label=GRAPH, library=True)
def metal_graph(q: Tensor, k: Tensor, v: Tensor, out: Tensor, *, causal: bool) -> None:
    """One MPSGraph a pass of query rows: the two products and the softmax of `products`.

    A graph reads dense tensors from their start, so more than one pass copies its rows of Q and of the output.
    """
    if not mpsgraph.takes(q, k, v, out, types=mpsgraph.PRODUCT_TYPES):
        raise Declined("MPSGraph reads dense float32, float16 or bfloat16 tensors from their start")
    b, h, rows, width = q.shape
    keys, values = k.reshape(b * h, k.shape[2], width), v.reshape(b * h, k.shape[2], v.shape[3])
    clean, bad = _finite(values) if causal else (values, None)
    stream = out.device.launch_stream()
    for start, stop in _passes(q, k, v, out):
        whole = stop - start == rows
        part = q if whole else contiguous(_rows(q, start, stop)).reshape(b, h, stop - start, width)
        into = out if whole else out.device._empty(out.dtype, b, h, stop - start, out.shape[3])
        mpsgraph.attend(part, k, clean.reshape(*v.shape), into, stream, first=start if causal else None)
        if not whole:
            copy_into(into.reshape(b * h, stop - start, out.shape[3]), _rows(out, start, stop))
        if bad is not None:
            visible(_rows(q, start, stop), keys, values, bad, _rows(out, start, stop), width**-0.5, start)


def _passes(q: Tensor, k: Tensor, v: Tensor, out: Tensor) -> Iterator[tuple[int, int]]:
    """The first and past-the-last query rows of each equal pass of a body that stores the scores."""
    rows = q.shape[2]
    chunk = ceildiv(rows, ceildiv(rows, _fit(q, k, v, out)))
    return ((start, min(start + chunk, rows)) for start in range(0, rows, chunk))


def _fit(q: Tensor, k: Tensor, v: Tensor, out: Tensor) -> int:
    """The query rows a pass stores: an eighth of the device's memory and the y axis of its grid at most."""
    b, h, _, _ = q.shape
    if not all(layout_of(each).contiguous and layout_of(each).row_major for each in (q, k, v, out)):
        raise Declined("the stacked products take dense row-major Q, K, V and output")
    device, stored = out.device.adapter, 8 * b * h * k.shape[2]
    if not (fit := (device.memory.total or 0) // 8 // stored):
        raise Declined("one query row's scores and their softmax would hold more than an eighth of the memory")
    return min(fit, grid_limits(device.limits.max_grid)[1])


def _rows[E: T.Scalar](tensor: Tensor[E], start: int, stop: int) -> Tensor[E]:
    """Rows `start` to `stop` of every batch and head, as a (batch * head, rows, width) view."""
    b, h, rows, width = tensor.shape
    return tensor._alias(tensor.view.compose((b * h, stop - start, width), (rows * width, width, 1), start * width))


def _finite(values: Tensor) -> tuple[Tensor, Tensor]:
    """V with 0 for each value that is not finite, and each column's first key that holds one."""
    stacks, _, width = values.shape
    device = values.device
    clean, bad = device._empty(values.dtype, *values.shape), device._empty(T.i32, stacks, width)
    lanes = device.target.block_lanes(ROW_LANES)
    for stack, count in spans(stacks, grid_limits(device.adapter.limits.max_grid)[1]):
        finite(values, clean, bad, stack, lanes, launch=Blocks(width, count, threads=lanes))
    return clean, bad


@value
class Stored:
    """What a pass of `products` stores, allocated once a call for its longest pass."""

    halves: tuple[Tensor, ...]
    scores: Tensor
    weights: tuple[Tensor, ...]

    def attend(self, q: Tensor, kt: Tensor, v: Tensor, out: Tensor, first: int | None) -> None:
        """Run a pass. A causal one names `first`, the row of its first query, and takes V's finite values."""
        stacks, rows, width = q.shape
        keys = v.shape[1]
        kept = self.trimmed(stacks * rows)
        matmul(q, kt, out=kept.scores.reshape(stacks, rows, keys))
        softmax_rows(kept.scores, *kept.weights, scale=width**-0.5, lower=None if first is None else (rows, first))
        stacked = [each.reshape(stacks, rows, keys) for each in kept.weights]
        if kept.halves:
            halves = zip(stacked, kept.halves, strict=True)
            joined(*(matmul(each, v, out=half.reshape(*out.shape)) for each, half in halves), out)
        else:
            matmul(stacked[0], v, out=out)

    @classmethod
    def of(cls, device: Device, dtype: type[T.Scalar], rows: int, keys: int, values: int) -> Stored:
        split = dtype != f32
        return cls(
            halves=tuple(device._empty(f32, rows, values) for _ in range(2 * split)),
            scores=device._empty(f32, rows, keys),
            weights=tuple(device._empty(dtype, rows, keys) for _ in range(1 + split)),
        )

    def trimmed(self, rows: int) -> Stored:
        """A view of the first `rows` rows of each tensor."""
        if rows == self.scores.shape[0]:
            return self

        def view(tensor: Tensor) -> Tensor:
            return tensor._alias(tensor.view.compose((rows, tensor.shape[1]), (tensor.shape[1], 1), 0))

        return Stored(
            halves=tuple(view(each) for each in self.halves),
            scores=view(self.scores),
            weights=tuple(view(each) for each in self.weights),
        )


def _output(q: Tensor, k: Tensor, v: Tensor, *, grouped: bool = False, out: Tensor | None = None) -> Tensor:
    """The checked operands' output: `out` when given with the result's shape and type, else allocated."""
    device = place((q, k, v) if out is None else (q, k, v, out))
    if len(q.shape) != 4 or len(k.shape) != 4 or len(v.shape) != 4:
        raise ValueError("attention expects batch, head, sequence and width axes on Q, K and V")
    b, h, rows, width = q.shape
    keys, values = k.shape[2], v.shape[3]
    heads = k.shape[1] if grouped else h
    if heads != h and (not heads or h % heads):
        raise ValueError(f"attention needs query heads ({h}) divisible by key/value heads ({heads})")
    if k.shape != (b, heads, keys, width) or v.shape[:3] != (b, heads, keys) or min(width, values) < 1:
        raise ValueError(f"attention has incompatible Q, K and V shapes {q.shape}, {k.shape}, {v.shape}")
    if q.dtype not in (f16, bf16, f32) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("attention requires one of float16, bfloat16 or float32 shared by Q, K and V")
    if b * h * rows and not keys:
        raise ZeroDivisionError("attention cannot normalize a query that has no keys")
    if out is None:
        return device._empty(q.dtype, b, h, rows, values)
    if out.shape != (b, h, rows, values) or out.dtype != q.dtype:
        wanted, given = f"{name_of(q.dtype)}{[b, h, rows, values]}", f"{name_of(out.dtype)}{[*out.shape]}"
        raise TypeError(f"attention writes {wanted}, and `out` is {given}")
    return out


def _fused(q: Tensor, k: Tensor, v: Tensor, out: Tensor, *, causal: bool) -> Iterator[Launch]:
    """The launches of krn's own kernels: the prefill's tiles, or streamed rows without a matrix unit."""
    device = out.device
    b, h, rows, width = q.shape
    if rows == 1 or device.target.matrix_unit is MatrixUnit.NONE:
        yield from _streamed(q, k, v, out, causal=causal)
        return
    high, wide, step, deep, threads = _tile(device.target, q, v, causal=causal)
    count = b * h * ceildiv(rows, high) * ceildiv(v.shape[3], wide)
    kt = k.transpose(0, 1, 3, 2)
    for first, launch in launches(count, device.adapter.limits.max_grid, threads):
        yield prefill, (q, kt, v, out, width**-0.5, 1, first, high, wide, step, deep, causal), launch


def _tile(target: Target, q: Tensor, v: Tensor, *, causal: bool) -> tuple[int, int, int, int, int]:
    """The rows, columns of V, keys and features of the prefill's tile, and the threads of its block.

    A unit that multiplies whole tiles takes the features at once. Four warps hold a tile of 64 where the block's
    shared memory fits its staging, and of 32 for a causal call, which stages its keys twice. Elsewhere one warp holds
    the tile of 16.
    """
    if takes_whole_tiles(target, q.dtype):
        return TILE_SIDE, TILE_SIDE, TILE_SIDE, min(q.shape[3], DEEP), target.warp_size
    if target.shared_bytes < STAGED:
        return TILE, TILE, TILE, TILE, target.warp_size
    side = 2 * TILE if causal else 4 * TILE
    return side, min(WIDE, ceildiv(v.shape[3], TILE) * TILE), side, TILE, 4 * target.warp_size


def _streamed(q: Tensor, k: Tensor, v: Tensor, out: Tensor, *, causal: bool) -> Iterator[Launch]:
    """The launches of independent query rows: a thread a chunk of keys, then a merge of a row's chunks."""
    device = out.device
    b, h, rows, width = q.shape
    keys, values = k.shape[2], v.shape[3]
    seen = min(rows, keys) if causal else keys
    chunk = max(1, isqrt(7 * seen // width)) if rows == 1 else seen
    parts = ceildiv(seen, chunk)
    stats = device._empty(f32, b, h, rows, parts, 2) if parts > 1 else device._empty(f32, 1, 1, 1, 1, 2)
    states = out.reshape(b, h, rows, 1, values) if parts == 1 else device._empty(f32, b, h, rows, parts, values)
    yield attend, (q, k, v, states, stats, width**-0.5, chunk, causal), None
    if parts > 1:
        yield merge, (states, stats, out), None
