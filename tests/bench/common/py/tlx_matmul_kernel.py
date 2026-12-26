"""Shared by the TLX versions of the leaderboard's products: a product whose sums stay in tensor memory.

Adapted from TLX's warp-specialized product (triton/language/extra/tlx/tutorials/blackwell_gemm_ws.py, fbtriton 3.7.4):
one block an SM walks the tiles, a warp loads both operands through the tensor copy engine, a warp issues the products
and the other warps store the sums, each at its own pace through rings in shared and tensor memory."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra import tlx
from triton.tools.tensor_descriptor import TensorDescriptor
from triton_matmul_kernel import matmul_kernel

COPY_BYTES = 16
LONGEST_SUM = 32768
NARROW, NARROW_RUN = 16, 512
TENSOR_MEMORY = (10, 11)
TUTORIAL = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8, "num_warps": 8}


class Tile(NamedTuple):
    """What a product is compiled for: tiles of `high` by `wide` sums, taken in steps of `deep` and stored in strips.

    They run down `group` rows at a time over `blocks` blocks, `pair` of them sharing B's columns. A block holds `slots`
    steps of A and B and the sums of `held` tiles. A `flipped` product has A stored as (k, m). A sum too long for one
    block is cut into runs of `run`."""

    wide: int
    blocks: int = 1
    pair: int = 1
    flipped: bool = False
    high: int = 128
    deep: int = 64
    strip: int = 64
    group: int = 8
    slots: int = 4
    held: int = 2
    run: int = 8192


@triton.jit
def ring(turn, slots: tl.constexpr):
    """The slot a turn uses in a ring of `slots`, and the phase its barrier has in that turn."""
    return turn % slots, (turn // slots) & 1


@triton.jit
def tile_corner(index, rows, columns, tile: tl.constexpr):
    """The first row and column of a tile, tiles running down a group of rows to keep B's columns in the L2."""
    first = (index // (tile.group * columns)) * tile.group
    height = min(rows - first, tile.group)
    left = index % (tile.group * columns)
    return (first + left % height) * tile.high, (left // height) * tile.wide


@triton.jit
def load_tiles(a_desc, b_desc, loaded, grid, tile: tl.constexpr):
    """Bring each step of A and B of this block's tiles into the ring, a pair of blocks taking half of B each."""
    a_ring, b_ring, full, empty = loaded
    rows, columns, steps = grid
    half: tl.constexpr = tile.wide // tile.pair
    size: tl.constexpr = tile.deep * (tile.high + half) * tlx.size_of(tlx.dtype_of(a_desc))
    side = tlx.cluster_cta_rank() * half if tile.pair == 2 else 0
    turn = 0
    for index in range(tl.program_id(0), rows * columns, tile.blocks):
        row, column = tile_corner(index, rows, columns, tile)
        for step in range(0, steps):
            slot, phase = ring(turn, tile.slots)
            tlx.barrier_wait(empty[slot], phase ^ 1)
            tlx.barrier_expect_bytes(full[slot], size)
            corner = [step * tile.deep, row] if tile.flipped else [row, step * tile.deep]
            tlx.async_descriptor_load(a_desc, a_ring[slot], corner, full[slot])
            tlx.async_descriptor_load(b_desc, b_ring[slot], [step * tile.deep, column + side], full[slot])
            turn += 1


@triton.jit
def multiply_tiles(loaded, summing, tiles, steps, tile: tl.constexpr):
    """Multiply every loaded step into the tile's sums, the first step starting them."""
    a_ring, b_ring, full, empty, both = loaded
    sums, summed, stored = summing
    leads = tlx.cluster_cta_rank() == 0 if tile.pair == 2 else False
    turn = 0
    for done in range(0, tl.cdiv(tiles - tl.program_id(0), tile.blocks)):
        place, side = ring(done, tile.held)
        tlx.barrier_wait(stored[place], side ^ 1)
        for step in range(0, steps):
            slot, phase = ring(turn, tile.slots)
            tlx.barrier_wait(full[slot], phase)
            if tile.pair == 2:
                tlx.barrier_arrive(both[slot], arrive_count=1, remote_cta_rank=0)
                tlx.barrier_wait(both[slot], phase=phase, pred=leads)
            tlx.async_dot(
                tlx.local_trans(a_ring[slot]) if tile.flipped else a_ring[slot],
                b_ring[slot],
                sums[place],
                use_acc=step > 0,
                mBarriers=[empty[slot]],
                two_ctas=tile.pair == 2,
                out_dtype=tl.float32,
            )
            turn += 1
        slot, phase = ring(turn - 1, tile.slots)
        tlx.barrier_wait(empty[slot], phase)
        tlx.barrier_arrive(summed[place], 1)


@triton.jit
def store_tiles(c_desc, staged, summing, grid, tile: tl.constexpr):
    """Store each finished tile in strips, rounded once to C's type."""
    sums, summed, stored = summing
    rows, columns, _ = grid
    for done in range(0, tl.cdiv(rows * columns - tl.program_id(0), tile.blocks)):
        row, column = tile_corner(tl.program_id(0) + done * tile.blocks, rows, columns, tile)
        place, side = ring(done, tile.held)
        tlx.barrier_wait(summed[place], side)
        for part in tl.static_range(tile.wide // tile.strip):
            strip = tlx.local_load(tlx.local_slice(sums[place], [0, part * tile.strip], [tile.high, tile.strip]))
            tlx.barrier_arrive(stored[place], 1)
            tlx.async_descriptor_store_wait(1)
            tlx.local_store(staged[part % 2], strip.to(tlx.dtype_of(c_desc)))
            tlx.async_descriptor_store(c_desc, staged[part % 2], [row, column + part * tile.strip])
        tlx.async_descriptor_store_wait(0)


@triton.jit
def product_kernel(a_desc, b_desc, c_desc, tile: tl.constexpr):
    half: tl.constexpr = tlx.dtype_of(a_desc)
    held: tl.constexpr = tile.held
    slots: tl.constexpr = tile.slots
    a_ring = tlx.local_alloc((tile.deep, tile.high) if tile.flipped else (tile.high, tile.deep), half, slots)
    b_ring = tlx.local_alloc((tile.deep, tile.wide // tile.pair), half, slots)
    sums = tlx.local_alloc((tile.high, tile.wide), tl.float32, held, tlx.storage_kind.tmem)
    staged = tlx.local_alloc((tile.high, tile.strip), half, 2)
    full, empty, both = tlx.alloc_barriers(slots), tlx.alloc_barriers(slots), tlx.alloc_barriers(slots, 2)
    summed, stored = tlx.alloc_barriers(held), tlx.alloc_barriers(held, tile.wide // tile.strip)
    rows = tl.cdiv(c_desc.shape[0], tile.high * tile.pair) * tile.pair
    columns, steps = tl.cdiv(c_desc.shape[1], tile.wide), tl.cdiv(b_desc.shape[0], tile.deep)
    tiles, grid = rows * columns, (rows, columns, steps)
    with tlx.async_tasks():
        with tlx.async_task("default"):
            store_tiles(c_desc, staged, (sums, summed, stored), grid, tile)
        with tlx.async_task(num_warps=1, num_regs=24):
            multiply_tiles((a_ring, b_ring, full, empty, both), (sums, summed, stored), tiles, steps, tile)
        with tlx.async_task(num_warps=1, num_regs=24):
            load_tiles(a_desc, b_desc, (a_ring, b_ring, full, empty), grid, tile)


@triton.jit
def run_kernel(out, left, right, sizes, tile: tl.constexpr):
    """Add one run of K to one tile of C, so that blocks share a long sum and the tensor cores see only short ones.

    They cut each step toward zero, which takes 0.6% off a sum of 2**20 positive halves and leaves 0.07 on one that
    cancels."""
    m, n, k, a_down, a_across, b_down, b_across = sizes
    high: tl.constexpr = tile.high
    wide: tl.constexpr = tile.wide
    row = tl.program_id(0) * high + tl.arange(0, high)
    column = tl.program_id(1) * wide + tl.arange(0, wide)
    a_row = left + (row.to(tl.int64) * a_down)[:, None]
    b_column = right + (column.to(tl.int64) * b_across)[None, :]
    first = tl.program_id(2) * tile.run
    total = tl.zeros((high, wide), dtype=tl.float32)
    for start in range(first, tl.minimum(first + tile.run, k), tile.deep):
        step = start + tl.arange(0, tile.deep).to(tl.int64)
        a_step = tl.load(a_row + (step * a_across)[None, :], (row[:, None] < m) & (step[None, :] < k), 0.0)
        b_step = tl.load(b_column + (step * b_down)[:, None], (column[None, :] < n) & (step[:, None] < k), 0.0)
        total = tl.dot(a_step, b_step, total, input_precision="ieee")
    tl.atomic_add(out + row[:, None] * n + column[None, :], total, mask=(row[:, None] < m) & (column[None, :] < n))


def fits_tensor_memory(*matrices: torch.Tensor) -> bool:
    """Whether the card has tensor memory and its copy engine can move these matrices.

    Their dtype must be a half and, whatever their shape, their rows must lie a multiple of 16 bytes apart."""
    return torch.cuda.get_device_capability()[0] in TENSOR_MEMORY and all(
        t.dtype in (torch.float16, torch.bfloat16)
        and t.stride(0) * t.element_size() % COPY_BYTES == t.data_ptr() % COPY_BYTES == 0
        for t in matrices
    )


def tiled_product(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, *, flipped: bool = False) -> None:
    """Write A @ B, or the transpose of A by B when `flipped`, into C, a block an SM at most.

    The shape of `a` is (m, k), or (k, m) when flipped, that of `b` (k, n) and that of `c` (m, n), each of a dtype and
    layout that `fits_tensor_memory`."""
    m, n = c.shape
    tile = Tile(wide=256 if n > 128 else 128, pair=2 if m > 128 else 1, flipped=flipped)
    tiles = triton.cdiv(m, tile.high * tile.pair) * tile.pair * triton.cdiv(n, tile.wide)
    units = torch.cuda.get_device_properties(a.device).multi_processor_count
    tile = tile._replace(blocks=min(units // tile.pair * tile.pair, tiles))
    product_kernel[(tile.blocks,)](
        TensorDescriptor.from_tensor(a, [tile.deep, tile.high] if flipped else [tile.high, tile.deep]),
        TensorDescriptor.from_tensor(b, [tile.deep, tile.wide // tile.pair]),
        TensorDescriptor.from_tensor(c, [tile.high, tile.strip]),
        tile,
        ctas_per_cga=(tile.pair, 1, 1),
        num_warps=4,
    )


def product(a: torch.Tensor, b: torch.Tensor, *, flipped: bool = False) -> torch.Tensor:
    """A @ B, or the transpose of A by B when `flipped`.

    The shape of `a` is (m, k), or (k, m) when flipped, and that of `b` is (k, n). The result has the shape (m, n) and
    the dtype of `a`."""
    left = a.T if flipped else a
    (m, k), n = left.shape, b.shape[1]
    if k > (NARROW_RUN if n == 1 else LONGEST_SUM):
        return _summed_in_runs(left, b)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    if fits_tensor_memory(a, b, out):
        tiled_product(a, b, out, flipped=flipped)
        return out
    grid = (triton.cdiv(m, TUTORIAL["BLOCK_M"]) * triton.cdiv(n, TUTORIAL["BLOCK_N"]),)
    matmul_kernel[grid](out, left, b, m, n, k, *left.stride(), *b.stride(), *out.stride(), **TUTORIAL)
    return out


def _summed_in_runs(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """A @ B in the operands' type with K cut into runs, each a block of its own.

    The runs of a narrow C are short, for its accuracy, and those of a wide one long, for fewer atomic adds."""
    (m, k), n = a.shape, b.shape[1]
    total = torch.zeros((m, n), device=a.device, dtype=torch.float32)
    high = 128 if m > NARROW else NARROW
    tile = Tile(128, high=high, deep=32) if n > NARROW else Tile(NARROW, high=high, run=NARROW_RUN)
    grid = (triton.cdiv(m, high), triton.cdiv(n, tile.wide), triton.cdiv(k, tile.run))
    run_kernel[grid](total, a, b, (m, n, k, *a.stride(), *b.stride()), tile, num_warps=8)
    return total.to(a.dtype)
