"""NVFP4 GEMV in krn through the instruction itself, `mma.sync ... kind::mxf4nvf4.block_scale.scale_vec::4X`
(`krn.lang.nv.mma_sync_m16n8k64_mxf4nvf4`): a block multiplies a 16-row tile of one batch entry, the matrix as the A
operand and the vector as column 0 of B (the other seven columns repeat it and are dropped). Its `WARPS` warps take
turns along k, `SUMMED` instructions at a time, and meet at a barrier after each turn, so together they ask for each
row in runs of 512 bytes at once. Each lane loads its registers straight from device memory as 32-bit words of eight
codes, and its scales as words of four, with no stage. Each partial sum chains `SUMMED` instructions, whose unit adds
toward zero, before an f32 total takes it; the warps' totals meet in shared memory and the tile is written as float16.
The codes and the scales reach the kernel as u32 views of the bytes every library is given, the scales in the plain
(rows, k / 16) layout."""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Blocks, T, block, kernel, shared_array, thread
from krn.errors import TargetError
from krn.lang import nv
from tests.bench.B1_nvfp4_gemv.common import e4m3

SUMMED = 2  # the instructions of k each partial sum chains (the unit rounds each add into it toward zero)
ROWS = 16  # the rows of A one instruction multiplies
WARPS = 8  # the warps of a block, which share its tile's k: few rows in flight on an SM, in long runs


@kernel
def gemv(a, b, sa, sb, out) -> None:
    """`out[n, i] = sum over k of a[n, i, k] sa[n, i, k / 16] b[n, k] sb[n, k / 16]`. `a` (l, m, k / 8) and `b`
    (l, k / 8) are u32 words of eight e2m1 codes, `sa` (l, m, k / 64) and `sb` (l, k / 64) u32 words of the four e4m3
    scales of one instruction's 64 of k."""
    lows, highs = shared_array(T.f32, 32 * WARPS), shared_array(T.f32, 32 * WARPS)  # a lane's rows g and g + 8
    t = T.u32(thread.index().x)
    w, g, q = t // 32, t % 32 // 4, t % 4
    n, row = T.u32(block.index().y), T.u32(block.index().x) * ROWS
    top, scaled = row + g, row + g + 8 * (q % 2)
    steps = a.shape[2] // 8
    whole = steps - steps % SUMMED
    low, high = T.f32(0), T.f32(0)
    for turn in range(0, whole, SUMMED * WARPS):
        group = turn + SUMMED * w
        if group < whole:
            c0, c1, c2, c3 = T.f32(0), T.f32(0), T.f32(0), T.f32(0)
            for step in range(group, group + SUMMED):
                word = 8 * step + q
                c0, c1, c2, c3 = nv.mma_sync_m16n8k64_mxf4nvf4(
                    (a[n, top, word], a[n, top + 8, word], a[n, top, word + 4], a[n, top + 8, word + 4]),
                    (b[n, word], b[n, word + 4]),
                    (c0, c1, c2, c3),
                    sa[n, scaled, step],
                    sb[n, step],
                )
            low += c0
            high += c2
        block.sync()  # the warps' next turn asks DRAM for each row's next 512 bytes at once
    for last in range(whole + w, steps, WARPS):  # the steps past the last whole group, one a warp
        at = 8 * last + q
        c0, c1, c2, c3 = nv.mma_sync_m16n8k64_mxf4nvf4(
            (a[n, top, at], a[n, top + 8, at], a[n, top, at + 4], a[n, top + 8, at + 4]),
            (b[n, at], b[n, at + 4]),
            (T.f32(0), T.f32(0), T.f32(0), T.f32(0)),
            sa[n, scaled, last],
            sb[n, last],
        )
        low += c0
        high += c2
    lows[t] = low
    highs[t] = high
    block.sync()
    if t < ROWS:
        total = T.f32(0)
        for i in range(WARPS):
            total += lows[32 * i + 4 * (t % 8)] if t < 8 else highs[32 * i + 4 * (t % 8)]
        out[n, row + t] = total.to(T.f16)


@setup
def check(data, bench, device):
    a, b, sa, sb = data.inputs
    batch, rows, _ = a.shape
    held = [krn.tensor(x.view(np.uint32), device=device) for x in (a, b, e4m3(sa), e4m3(sb))]
    out = krn.empty((batch, rows), dtype=T.f16, device=device)
    reason = f"krn.lang.nv.mma_sync_m16n8k64_mxf4nvf4, NVFP4's instruction, is not available on {device.target.arch}"
    with NamedRefusal.on(TargetError, phrase="mma_sync_m16n8k64_mxf4nvf4 is not available", reason=reason):
        bench(gemv)(*held, out, launch=Blocks(rows // ROWS, batch, threads=32 * WARPS))
    data.check(out.numpy())
