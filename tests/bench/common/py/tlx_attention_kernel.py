"""Shared by the TLX versions of the leaderboard's attention: FlashAttention's forward over halves.

Adapted from TLX's warp-specialized attention (triton/language/extra/tlx/tutorials/blackwell_fa_ws.py, fbtriton 3.7.4):
scores and output sums stay in tensor memory, a warp loads keys and values through the tensor copy engine, a warp issues
the products, and groups of warps turn scores into weights and rescale the sums."""

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from tlx_matmul_kernel import ring
from triton.language.extra import tlx
from triton.tools.tensor_descriptor import TensorDescriptor

ROWS = 128
TENSOR_COLUMNS = 512


class HeadTile(NamedTuple):
    """What an attention is compiled for: heads of `width` values and scores multiplied by `scale`.

    A block takes `parts` tiles of `rows` queries over tiles of `keys` keys, `slots` tiles of keys and values loaded at
    once."""

    width: int
    parts: int
    scale: float
    causal: bool
    rows: int = ROWS
    keys: int = ROWS
    slots: int = 3


@triton.jit
def load_tiles(operands, loaded, block, tile: tl.constexpr):
    """Load this block's queries once, then its keys and values in turns, each into a slot that is free."""
    q_tiles, kv_tiles, q_full, kv_full, kv_empty = loaded
    row, head, steps = block
    parts: tl.constexpr = tile.parts
    line: tl.constexpr = tile.width * tlx.size_of(tlx.dtype_of(operands[0]))
    for part in tl.static_range(parts):
        tlx.barrier_expect_bytes(q_full[part], tile.rows * line)
        tlx.async_descriptor_load(operands[0], q_tiles[part], [head, row + part * tile.rows, 0], q_full[part])
    for step in range(0, steps):
        for second in tl.static_range(2):
            slot, phase = ring(2 * step + second, tile.slots)
            tlx.barrier_wait(kv_empty[slot], phase ^ 1)
            tlx.barrier_expect_bytes(kv_full[slot], tile.keys * line)
            tlx.async_descriptor_load(operands[1 + second], kv_tiles[slot], [head, step * tile.keys, 0], kv_full[slot])


@triton.jit
def multiply_tiles(loaded, weighing, summing, steps, tile: tl.constexpr):
    """Queries by keys into the scores, then weights by values into the sums, for each tile of keys.

    The last product to read a tile of keys or values frees its slot."""
    q_tiles, kv_tiles, q_full, kv_full, kv_empty = loaded
    scores, weights, scored, weighed = weighing
    sums, scaled, summed = summing
    parts: tl.constexpr = tile.parts
    for part in tl.static_range(parts):
        tlx.barrier_wait(q_full[part], 0)
    for step in range(0, steps):
        phase = step & 1
        slot, turn = ring(2 * step, tile.slots)
        tlx.barrier_wait(kv_full[slot], turn)
        keys = tlx.local_trans(kv_tiles[slot])
        for part in tl.static_range(parts):
            done = [scored[part], kv_empty[slot]] if part == parts - 1 else [scored[part]]
            tlx.async_dot(q_tiles[part], keys, scores[part], use_acc=False, mBarriers=done)
        slot, turn = ring(2 * step + 1, tile.slots)
        tlx.barrier_wait(kv_full[slot], turn)
        for part in tl.static_range(parts):
            tlx.barrier_wait(weighed[part], phase)
            tlx.barrier_wait(scaled[part], phase)
            done = [summed[part], kv_empty[slot]] if part == parts - 1 else [summed[part]]
            tlx.async_dot(weights[2 * part + 1], kv_tiles[slot], sums[part], use_acc=step > 0, mBarriers=done)


@triton.jit
def weigh_scores(weighing, signals, part, block, tile: tl.constexpr):
    """Weigh each tile of scores against the highest score so far, and tell how much the old sums shrink."""
    scores, weights, columns = weighing
    scored, weighed, told, heard, finished = signals
    row, keys, steps = block
    rows = row + part * tile.rows + tl.arange(0, tile.rows)
    high = tl.full([tile.rows], -float("inf"), tl.float32)
    total = tl.full([tile.rows], 0.0, tl.float32)
    for step in range(0, steps):
        phase = step & 1
        tlx.barrier_wait(scored[part], phase)
        score = tlx.local_load(scores[part])
        key = step * tile.keys + tl.arange(0, tile.keys)
        seen = key[None, :] < keys
        if tile.causal:
            seen = seen & (key[None, :] <= rows[:, None])
        score = tl.where(seen, score * tile.scale, -float("inf"))
        peak = tl.maximum(high, tl.max(score, 1))
        shrink = tl.math.exp2(high - peak)
        tlx.barrier_wait(heard[part], phase ^ 1)
        tlx.local_store(columns[part * tile.keys], shrink[:, None])
        tlx.barrier_arrive(told[part])
        weight = tl.math.exp2(score - peak[:, None])
        tlx.local_store(weights[2 * part + 1], weight.to(weights.dtype))
        tlx.barrier_arrive(weighed[part])
        total = total * shrink + tl.sum(weight, 1)
        high = peak
    tlx.local_store(columns[part * tile.keys + 1], total[:, None])
    tlx.barrier_arrive(finished[part])


@triton.jit
def rescale_sums(out, relayed, summing, block, tile: tl.constexpr):
    """Shrink the sums before each new product, and store them over the total weight after the last."""
    columns, told, heard, finished = relayed
    sums, scaled, summed = summing
    row, head, queries, steps = block
    parts: tl.constexpr = tile.parts
    for step in range(0, steps):
        phase = step & 1
        for part in tl.static_range(parts):
            tlx.barrier_wait(told[part], phase)
            shrink = tlx.local_load(columns[part * tile.keys])
            tlx.barrier_arrive(heard[part])
            tlx.local_store(sums[part], tlx.local_load(sums[part]) * shrink)
            tlx.barrier_arrive(scaled[part])
    dims = tl.arange(0, tile.width)
    for part in tl.static_range(parts):
        tlx.barrier_wait(finished[part], 0)
        total = tlx.local_load(columns[part * tile.keys + 1])
        tlx.barrier_wait(summed[part], (steps - 1) & 1)
        rows = row + part * tile.rows + tl.arange(0, tile.rows)
        value = tlx.local_load(sums[part]) / total
        places = out + ((head * queries + rows).to(tl.int64) * tile.width)[:, None] + dims[None, :]
        tl.store(places, value.to(out.dtype.element_ty), rows[:, None] < queries)


@triton.jit
def prefill_kernel(q_desc, k_desc, v_desc, out, tile: tl.constexpr):
    half: tl.constexpr = tlx.dtype_of(k_desc)
    parts: tl.constexpr = tile.parts
    slots: tl.constexpr = tile.slots
    q_tiles = tlx.local_alloc((tile.rows, tile.width), half, parts)
    kv_tiles = tlx.local_alloc((tile.keys, tile.width), half, slots)
    scores = tlx.local_alloc((tile.rows, tile.keys), tl.float32, parts, tlx.storage_kind.tmem)
    weights = tlx.local_alloc((tile.rows, tile.keys), half, 2 * parts, tlx.storage_kind.tmem, reuse=scores)
    columns = tlx.local_alloc((tile.rows, 1), tl.float32, tile.keys * parts, tlx.storage_kind.tmem, reuse=scores)
    sums = tlx.local_alloc((tile.rows, tile.width), tl.float32, parts, tlx.storage_kind.tmem)
    q_full, kv_full, kv_empty = tlx.alloc_barriers(parts), tlx.alloc_barriers(slots), tlx.alloc_barriers(slots)
    scored, weighed, scaled = tlx.alloc_barriers(parts), tlx.alloc_barriers(parts), tlx.alloc_barriers(parts)
    told, heard = tlx.alloc_barriers(parts), tlx.alloc_barriers(parts)
    summed, finished = tlx.alloc_barriers(parts), tlx.alloc_barriers(parts)
    queries, keys = q_desc.shape[1], k_desc.shape[1]
    row, head = tl.program_id(0) * tile.rows * parts, tl.program_id(1)
    steps = tl.cdiv(tl.minimum(keys, row + tile.rows * parts) if tile.causal else keys, tile.keys)
    with tlx.async_tasks():
        with tlx.async_task("default"):
            relayed = (columns, told, heard, finished)
            rescale_sums(out, relayed, (sums, scaled, summed), (row, head, queries, steps), tile)
        with tlx.async_task(num_warps=4, registers=152, replicate=parts):
            signals = (scored, weighed, told, heard, finished)
            part = tlx.async_task_replica_id()
            weigh_scores((scores, weights, columns), signals, part, (row, keys, steps), tile)
        with tlx.async_task(num_warps=1, registers=24):
            loaded = (q_tiles, kv_tiles, q_full, kv_full, kv_empty)
            multiply_tiles(loaded, (scores, weights, scored, weighed), (sums, scaled, summed), steps, tile)
        with tlx.async_task(num_warps=1, registers=24):
            loaded = (q_tiles, kv_tiles, q_full, kv_full, kv_empty)
            load_tiles((q_desc, k_desc, v_desc), loaded, (row, head, steps), tile)


def prefill(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool = False) -> torch.Tensor:
    """The attention of every query over every key, or over no later key when `causal`.

    A block serves a head and 256 queries. The shape of `q` is (batch, heads, queries, D), and that of `k` and `v` is
    (batch, heads, keys, D). The result has the shape and the dtype of `q`."""
    batch, heads, queries, width = q.shape
    parts = 2 if queries > ROWS and 2 * (ROWS + width) <= TENSOR_COLUMNS else 1
    tile = HeadTile(width, parts, math.log2(math.e) / math.sqrt(width), causal)
    out = torch.empty_like(q)

    def view(tensor):
        rows = tensor.shape[2]
        return TensorDescriptor(tensor, (batch * heads, rows, width), (rows * width, width, 1), [1, ROWS, width])

    grid = (triton.cdiv(queries, ROWS * parts), batch * heads)
    prefill_kernel[grid](view(q), view(k), view(v), out, tile, num_warps=4)
    return out
