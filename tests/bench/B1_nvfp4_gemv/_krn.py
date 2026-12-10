"""NVFP4 GEMV in krn through the instruction itself, `mma.sync ... kind::mxf4nvf4.block_scale.scale_vec::4X`
(`krn.lang.nv.mma_sync_m16n8k64_mxf4nvf4`): each warp multiplies a 16-row tile of one batch entry over a share of k,
the matrix as the A operand and the vector as column 0 of B (the other seven columns repeat it and are dropped). A
block of `WARPS` warps holds `WARPS / splits` tiles, each split `splits` ways along k where the tiles alone leave the
card short of loads in flight. Each lane loads its registers straight from device memory as 32-bit words of eight
codes, and its scales as words of four, with no stage. Each partial sum chains `SUMMED` instructions, whose unit adds
toward zero, before an f32 total takes it; a tile's splits meet in shared memory and it is written as float16. The
codes and the scales reach the kernel as u32 views of the bytes every library is given, the scales in the plain
(rows, k / 16) layout."""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Blocks, T, block, kernel, shared_array, thread
from krn.errors import TargetError
from krn.lang import nv
from tests.bench.B1_nvfp4_gemv.common import e4m3

SUMMED = 4  # the instructions of k each partial sum chains: the unit rounds each add into it toward zero
ROWS = 16  # the rows of A one instruction multiplies
WARPS = 4  # the warps of a block
IN_FLIGHT = 1792  # the warps the card is given at least, where k splits: about 21 on each of the RTX 5080's 84 SMs


@kernel
def gemv(a, b, sa, sb, out, splits: int) -> None:
    """`out[n, i] = sum over k of a[n, i, k] sa[n, i, k / 16] b[n, k] sb[n, k / 16]`. `a` (l, m, k / 8) and `b`
    (l, k / 8) are u32 words of eight e2m1 codes, `sa` (l, m, k / 64) and `sb` (l, k / 64) u32 words of the four e4m3
    scales of one instruction's 64 of k."""
    lows, highs = shared_array(T.f32, 128), shared_array(T.f32, 128)  # a lane's totals of rows g and g + 8
    t = T.u32(thread.index().x)
    w, g, q = t // 32, t % 32 // 4, t % 4
    held = WARPS // splits
    tiles = out.shape[1] // ROWS
    tile = T.u32(block.index().x) * held + w % held
    n, row = tile // tiles, tile % tiles * ROWS
    top, scaled = row + g, row + g + 8 * (q % 2)
    steps = a.shape[2] // 8
    share = (steps + splits - 1) // splits
    first = w // held * share
    last = steps if first + share > steps else first + share
    low, high = T.f32(0), T.f32(0)
    for group in range(first, last, SUMMED):
        c0, c1, c2, c3 = T.f32(0), T.f32(0), T.f32(0), T.f32(0)
        for s in range(SUMMED):
            step = group + s
            at = step if step < last else last - 1
            word = 8 * at + q
            scale = sa[n, scaled, at] if step < last else T.u32(0)
            c0, c1, c2, c3 = nv.mma_sync_m16n8k64_mxf4nvf4(
                (a[n, top, word], a[n, top + 8, word], a[n, top, word + 4], a[n, top + 8, word + 4]),
                (b[n, word], b[n, word + 4]),
                (c0, c1, c2, c3),
                scale,
                sb[n, at],
            )
        low += c0
        high += c2
    lows[t] = low
    highs[t] = high
    block.sync()
    if t < held * ROWS:
        r, total = t % ROWS, T.f32(0)
        for i in range(splits):
            lane = (i * held + t // ROWS) * 32 + 4 * (r % 8)
            total += lows[lane] if r < 8 else highs[lane]
        mine = T.u32(block.index().x) * held + t // ROWS
        out[mine // tiles, mine % tiles * ROWS + r] = total.to(T.f16)


def splits_for(tiles: int) -> int:
    """The ways k splits: the most of 1, 2 and `WARPS` that keeps the tiles' warps within about `IN_FLIGHT`."""
    return max(ways for ways in (1, 2, WARPS) if ways == 1 or tiles * ways <= IN_FLIGHT)


@setup
def check(data, bench, device):
    a, b, sa, sb = data.inputs
    batch, rows, _ = a.shape
    held = [krn.tensor(x.view(np.uint32), device=device) for x in (a, b, e4m3(sa), e4m3(sb))]
    out = krn.empty((batch, rows), dtype=T.f16, device=device)
    tiles = batch * rows // ROWS
    splits = splits_for(tiles)
    launch = Blocks(tiles * splits // WARPS, threads=32 * WARPS)
    reason = f"krn.lang.nv.mma_sync_m16n8k64_mxf4nvf4, NVFP4's instruction, is not available on {device.target.arch}"
    with NamedRefusal.on(TargetError, phrase="mma_sync_m16n8k64_mxf4nvf4 is not available", reason=reason):
        bench(gemv)(*held, out, splits, launch=launch)
    data.check(out.numpy())
