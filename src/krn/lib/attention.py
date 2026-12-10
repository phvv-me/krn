from math import prod
from typing import TYPE_CHECKING

from .. import Blocks, T, arange, full, items, kernel, math, pipelined, zeros
from .._internals.arithmetic import ceildiv
from ..facts.targets import CPU, NV, Apple, MatrixUnit
from ..frontend.memory import Tensor
from ..layout import layout_of
from ..math import exp
from ..runtime.api import place
from ..types.numbers.floating import bf16, f16, f32
from . import lib
from .candidates import Declined
from .general import General
from .held import held
from .tensor_copy import contiguous, copy_into
from .tensor_scan import softmax_rows
from .tiles import coordinates, launches

if TYPE_CHECKING:
    from ..debug import Explanation
    from ..frontend.kernel import Kernel
    from ..runtime.api import HostArgument

_TILE = 16


@kernel
def _update(q, kt, v, peak, mass, weighted, batch, head, row, col, key: T.i64, scale: f32, stages: int, diagonal=False):
    scores = zeros(f32, _TILE, _TILE)
    for features in pipelined(q.shape[3], _TILE, stages=stages):
        scores += q[batch, head, row : row + _TILE, features] @ kt[batch, head, features, key : key + _TILE]
    positions = arange(_TILE, 1, rank=2, start=key)
    scores = math.where(positions < v.shape[2], scores * scale, -math.inf)
    if diagonal:
        scores = math.where(positions <= arange(_TILE, 0, rank=2, start=row), scores, -math.inf)
    next_peak = math.max(peak, scores.max(axis=1, keepdims=True))
    previous = exp(peak - next_peak)
    weights = exp(scores - next_peak)
    mass = mass * previous + weights.sum(axis=1, keepdims=True)
    weighted = weighted * previous
    if diagonal:
        # A future NaN would still enter a matrix product with zero weight.
        for index in range(key, min(key + _TILE, v.shape[2])):
            fraction = math.where(positions == index, weights, zeros(f32, _TILE, _TILE)).sum(axis=1, keepdims=True)
            value = v[batch, head, index, col : col + _TILE].to(f32)
            visible_value = math.where(arange(_TILE, 0, rank=2, start=row) >= index, value, 0.0)
            weighted += fraction * visible_value
    else:
        rounded = weights.to(v.dtype)
        values = v[batch, head, key : key + _TILE, col : col + _TILE]
        weighted += rounded @ values
        if v.dtype.bits < 32:
            weighted += (weights - rounded.to(f32)).to(v.dtype) @ values
    return next_peak, mass, weighted


@kernel
def _prefill(q, kt, v, out, scale: f32, stages: int, first: T.i64, causal=False):
    col_tiles = (v.shape[3] + _TILE - 1) // _TILE
    row_tiles = (q.shape[2] + _TILE - 1) // _TILE
    tx, ty, group = coordinates(first, col_tiles, row_tiles)
    batch, head = group // q.shape[1], group % q.shape[1]
    row, col = ty * _TILE, tx * _TILE
    peak = full(f32, -math.inf, _TILE, 1)
    mass = zeros(f32, _TILE, 1)
    weighted = zeros(f32, _TILE, _TILE)
    limit = min(v.shape[2], row) if causal else v.shape[2]
    for key in range(0, limit, _TILE):
        peak, mass, weighted = _update(q, kt, v, peak, mass, weighted, batch, head, row, col, key, scale, stages)
    if causal:
        for key in range(row, min(v.shape[2], row + _TILE), _TILE):
            peak, mass, weighted = _update(
                q, kt, v, peak, mass, weighted, batch, head, row, col, key, scale, stages, True
            )
    out[batch, head, row : row + _TILE, col : col + _TILE] = (weighted / mass).to(out.dtype)


@kernel
def _include(high, total, weighted, next_high, next_total, next_weighted):
    peak = max(high, next_high)
    prior_scale = exp(high - peak)
    scale = exp(next_high - peak)
    return peak, total * prior_scale + next_total * scale, weighted * prior_scale + next_weighted * scale


@kernel
def _attend(q, k, v, states, stats, scale: f32, chunk: int, causal=False):
    for b, h, row, part in items(q.shape[0], q.shape[1], q.shape[2], states.shape[3]):
        begin = part * chunk
        query = q[b, h, row, :].to(f32)
        high = (query * k[b, h, begin, :].to(f32)).sum() * scale
        total = 1.0
        weighted = v[b, h, begin, :].to(f32)
        end = min(begin + chunk, k.shape[2])
        if causal:
            end = min(end, row + 1)
        for key in range(begin + 1, end):
            score = (query * k[b, h, key, :].to(f32)).sum() * scale
            high, total, weighted = _include(high, total, weighted, score, 1.0, v[b, h, key, :].to(f32))
        if states.shape[3] > 1:
            stats[b, h, row, part, 0] = high
            stats[b, h, row, part, 1] = total
            states[b, h, row, part, :] = weighted.to(states.dtype)
        else:
            states[b, h, row, part, :] = (weighted / total).to(states.dtype)


@kernel
def _merge(states, stats, out):
    for b, h, row in items(out.shape[0], out.shape[1], out.shape[2]):
        high = stats[b, h, row, 0, 0]
        total = stats[b, h, row, 0, 1]
        weighted = states[b, h, row, 0, :]
        for part in range(1, states.shape[3]):
            high, total, weighted = _include(
                high, total, weighted, stats[b, h, row, part, 0], stats[b, h, row, part, 1], states[b, h, row, part, :]
            )
        out[b, h, row, :] = (weighted / total).to(out.dtype)


@held
def attention(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = False) -> Tensor:
    """Forward scaled dot-product attention for BHSD tensors of one floating dtype.

    Strided views keep their batch and head axes. Q and K share their head width. V can have a different width.
    With `causal=True`, query row i admits keys 0 through i, including when Q and K have different lengths.
    Prefill streams keys through an online softmax. CPUs and small M4 launches use independent query rows.
    A one-token query splits a long KV sequence across independent work items before merging their outputs.
    The first call of a size class also times two stacked products around a row softmax (`products`), which store the
    scores the prefill recomputes for each 16 columns of V and the CPU reads again for each query, and keeps the faster.
    Accumulation uses float32.
    The result has the query's dtype and the value's width.
    """
    out = _output(q, k, v)
    if prod(out.shape[:3]):
        attended(q, k, v, out, causal)
    return out


def explain_attention(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = False) -> tuple[Explanation, ...]:
    """Plan the launches of the fused route and report each kernel's instructions and tile handoffs in execution order.

    Planning allocates the usual output and scratch tensors. It does not execute the kernels.
    """
    plans: list[Explanation] = []
    out = _output(q, k, v)
    if prod(out.shape[:3]):
        _fused(q, k, v, out, causal, plans)
    return tuple(plans)


@General
def attended(q: Tensor, k: Tensor, v: Tensor, out: Tensor, causal: bool) -> None:
    """Attention into `out` by krn's fused kernels."""
    _fused(q, k, v, out, causal, None)


@attended.on(NV | Apple | CPU, label="products")
def products(q: Tensor, k: Tensor, v: Tensor, out: Tensor, causal: bool) -> None:
    """Attention as Q K^T by the library's stacked product, a softmax of its rows and their product with V.

    The prefill recomputes Q K^T for every 16 columns of V, so it does the products a sixteenth of V's width times
    over. This route stores the float32 scores instead, with their scaled softmax or a half type's two halves of it,
    so it takes dense row-major operands and runs the query rows in as few equal passes as keep those within an eighth
    of the device's memory, copying the rows of Q and of the output that a pass reads and writes when it runs more
    than one. A half type's weights enter the second product as the sum of two half values, as in the prefill. It
    declines a causal call, since a future value would still enter the second product with zero weight, and a NaN
    there with it.
    """
    b, h, rows, width = q.shape
    keys = k.shape[2]
    device = out.device
    if causal:
        raise Declined("a future NaN value would enter the second product with zero weight")
    if not all(layout_of(each).contiguous and layout_of(each).row_major for each in (q, k, v, out)):
        raise Declined("the stacked products take dense row-major Q, K, V and output")
    if not (fit := (device.adapter.memory.total or 0) // 8 // (8 * b * h * keys)):
        raise Declined("one query row's scores and their softmax would hold more than an eighth of the memory")
    chunk = ceildiv(rows, ceildiv(rows, fit))
    if chunk == rows:
        _products(q, k, v, out)
        return
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        part = contiguous(_rows(q, start, stop)).reshape(b, h, stop - start, width)
        held = device._empty(out.dtype, b, h, stop - start, out.shape[3])
        _products(part, k, v, held)
        copy_into(held.reshape(b * h, stop - start, out.shape[3]), _rows(out, start, stop))


def _rows[E: T.Scalar](tensor: Tensor[E], start: int, stop: int) -> Tensor[E]:
    """Rows `start` to `stop` of every batch and head of a dense (batch, head, row, width) tensor, as a view of shape
    (batch * head, stop - start, width)."""
    b, h, rows, width = tensor.shape
    return tensor._alias(tensor.view.compose((b * h, stop - start, width), (rows * width, width, 1), start * width))


def _products(q: Tensor, k: Tensor, v: Tensor, out: Tensor) -> None:
    """The products route on dense operands whose scores and softmax fit at once."""
    b, h, rows, width = q.shape
    keys = k.shape[2]
    device = out.device
    scores = device._empty(f32, b * h * rows, keys)
    lib.matmul(q, k.transpose(0, 1, 3, 2), out=scores.reshape(b, h, rows, keys))
    if v.dtype == f32:
        weights = device._empty(f32, *scores.shape)
        softmax_rows(scores, weights, scale=width**-0.5)
        lib.matmul(weights.reshape(b, h, rows, keys), v, out=out)
        return
    high, low = (device._empty(v.dtype, *scores.shape) for _ in range(2))
    softmax_rows(scores, high, low, width**-0.5)
    parts = [lib.matmul(each.reshape(b, h, rows, keys), v, out=device._empty(f32, *out.shape)) for each in (high, low)]
    _joined(*parts, out)


@kernel
def _joined(high, low, out):
    for batch, head, row, col in items(out):
        out[batch, head, row, col] = (high[batch, head, row, col] + low[batch, head, row, col]).to(out.dtype)


def _output(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """The checked operands' output, allocated."""
    device = place((q, k, v))
    if len(q.shape) != 4 or len(k.shape) != 4 or len(v.shape) != 4:
        raise ValueError("attention expects batch, head, sequence and width axes on Q, K and V")
    b, h, rows, width = q.shape
    keys, values = k.shape[2], v.shape[3]
    if k.shape != (b, h, keys, width) or v.shape[:3] != (b, h, keys) or min(width, values) < 1:
        raise ValueError(f"attention has incompatible Q, K and V shapes {q.shape}, {k.shape}, {v.shape}")
    if q.dtype not in (f16, bf16, f32) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("attention requires one of float16, bfloat16 or float32 shared by Q, K and V")
    if b * h * rows and not keys:
        raise ZeroDivisionError("attention cannot normalize a query that has no keys")
    return device._empty(q.dtype, b, h, rows, values)


def _fused(q: Tensor, k: Tensor, v: Tensor, out: Tensor, causal: bool, plans: list[Explanation] | None) -> None:
    """Attention into `out` by the prefill's tiles where the device has a matrix unit, else by independent query rows
    with a merge of the key chunks; `plans` collects each launch's explanation instead of running it."""

    def dispatch(fn: Kernel, *args: HostArgument, launch: Blocks | None = None) -> None:
        if plans is None:
            fn(*args, launch=launch)
        else:
            plans.append(fn.explain(*args, launch=launch))

    device = out.device
    b, h, rows, width = q.shape
    keys, values = k.shape[2], v.shape[3]
    small_m4 = device.target.arch == "apple_m4" and b * h * rows <= 128
    if rows > 1 and device.target.matrix_unit is not MatrixUnit.NONE and not small_m4:
        count = b * h * ceildiv(rows, _TILE) * ceildiv(values, _TILE)
        kt = k.transpose(0, 1, 3, 2)
        for first, launch in launches(count, device.adapter.limits.max_grid, device.target.warp_size):
            dispatch(_prefill, q, kt, v, out, width**-0.5, 1, first, causal, launch=launch)
        return
    visible = min(rows, keys) if causal else keys
    chunk = min(64, visible) if rows == 1 else visible
    parts = ceildiv(visible, chunk)
    stats = device._empty(f32, b, h, rows, parts, 2) if parts > 1 else device._empty(f32, 1, 1, 1, 1, 2)
    states = out.reshape(b, h, rows, 1, values) if parts == 1 else device._empty(f32, b, h, rows, parts, values)
    dispatch(_attend, q, k, v, states, stats, width**-0.5, chunk, causal)
    if parts > 1:
        dispatch(_merge, states, stats, out)
