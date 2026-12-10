from typing import TYPE_CHECKING

from .. import Blocks, T, arange, full, items, kernel, math, pipelined, zeros
from .._internals.arithmetic import ceildiv
from ..facts.targets import MatrixUnit
from ..frontend.memory import Tensor
from ..math import exp
from ..runtime.api import place
from ..types.numbers.floating import bf16, f16, f32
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


def attention(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = False) -> Tensor:
    """Forward scaled dot-product attention for BHSD tensors of one floating dtype.

    Strided views keep their batch and head axes. Q and K share their head width. V can have a different width.
    With `causal=True`, query row i admits keys 0 through i, including when Q and K have different lengths.
    Prefill streams keys through an online softmax. CPUs and small M4 launches use independent query rows.
    A one-token query splits a long KV sequence across independent work items before merging their outputs.
    Accumulation uses float32. The result has the query's dtype and the value's width.
    """
    return _attention(q, k, v, causal, None)


def explain_attention(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = False) -> tuple[Explanation, ...]:
    """Plan the same launches as attention and report each kernel's instructions and tile handoffs in execution order.

    Planning allocates the usual output and scratch tensors. It does not execute the kernels.
    """
    plans: list[Explanation] = []
    _attention(q, k, v, causal, plans)
    return tuple(plans)


def _attention(q: Tensor, k: Tensor, v: Tensor, causal: bool, plans: list[Explanation] | None) -> Tensor:
    def dispatch(fn: Kernel, *args: HostArgument, launch: Blocks | None = None) -> None:
        if plans is None:
            fn(*args, launch=launch)
        else:
            plans.append(fn.explain(*args, launch=launch))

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
    out = device._empty(q.dtype, b, h, rows, values)
    if b * h * rows == 0:
        return out
    small_m4 = device.target.arch == "apple_m4" and b * h * rows <= 128
    if rows > 1 and device.target.matrix_unit is not MatrixUnit.NONE and not small_m4:
        count = b * h * ceildiv(rows, _TILE) * ceildiv(values, _TILE)
        kt = k.transpose(0, 1, 3, 2)
        for first, launch in launches(count, device.adapter.limits.max_grid, device.target.warp_size):
            dispatch(_prefill, q, kt, v, out, width**-0.5, 1, first, causal, launch=launch)
        return out
    visible = min(rows, keys) if causal else keys
    chunk = min(64, visible) if rows == 1 else visible
    parts = ceildiv(visible, chunk)
    stats = device._empty(f32, b, h, rows, parts, 2) if parts > 1 else device._empty(f32, 1, 1, 1, 1, 2)
    states = out.reshape(b, h, rows, 1, values) if parts == 1 else device._empty(f32, b, h, rows, parts, values)
    dispatch(_attend, q, k, v, states, stats, width**-0.5, chunk, causal)
    if parts > 1:
        dispatch(_merge, states, stats, out)
    return out
