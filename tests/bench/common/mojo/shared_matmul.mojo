"""Shared by 14 Mojo versions of the leaderboard: BK, BM, BN, FULL, LOWER, REG_THREADS, TM, TN, UPPER, matmul, padded."""

from layout import row_major
from layout.tile_tensor import stack_allocation
from max.gpu import block_idx, thread_idx
from max.gpu.host.info import get_gpu_target
from max.gpu.sync import barrier
from std.math import ceildiv, fma


comptime BM = 64  # output rows per threadgroup
comptime BN = 64  # output columns per threadgroup
comptime BK = 16  # K walked per step through threadgroup tiles
comptime REG_THREADS = 16  # threads per side, 256 per threadgroup
comptime TM = 4  # output rows per thread
comptime TN = 4  # output columns per thread
comptime FULL = 0
comptime UPPER = 1
comptime LOWER = 2


def matmul[a_transposed: Bool, triangle: Int](
    m: Int64, n: Int64, k: Int64, k_slice: Int64, splits: Int64,
    a: Pointer[Float32, MutAnyOrigin], b: Pointer[Float32, MutAnyOrigin], c: Pointer[Float32, MutAnyOrigin],
):
    var big_m = Int(m)
    var big_n = Int(n)
    var big_k = Int(k)
    var slot = Int(block_idx.z)
    var batch = slot // Int(splits)
    var split = slot % Int(splits)
    var m0 = Int(block_idx.y) * BM
    var n0 = Int(block_idx.x) * BN
    var k_begin = split * Int(k_slice)
    var k_end = min(big_k, k_begin + Int(k_slice))
    comptime if triangle == UPPER:
        if n0 + BN <= m0:
            k_end = k_begin
    comptime if triangle == LOWER:
        if m0 + BM <= n0:
            k_end = k_begin
    var a_base = batch * big_m * big_k
    var b_base = batch * big_k * big_n
    var c_base = slot * big_m * big_n
    var a_tile = stack_allocation[dtype=DType.float32, address_space=.shared](row_major[BK, BM]())
    var b_tile = stack_allocation[dtype=DType.float32, address_space=.shared](row_major[BK, BN]())
    var ty = Int(thread_idx.y)
    var tx = Int(thread_idx.x)
    var t = ty * REG_THREADS + tx
    var acc = SIMD[DType.float32, TM * TN](0)
    var a_frag = SIMD[DType.float32, TM](0)
    var b_frag = SIMD[DType.float32, TN](0)
    for k0 in range(k_begin, k_end, BK):
        comptime for r in range(4):
            var e = r * REG_THREADS * REG_THREADS + t
            var am = e % BM if a_transposed else e // BK
            var ak = e // BM if a_transposed else e % BK
            var a_index = (k0 + ak) * big_m + m0 + am if a_transposed else (m0 + am) * big_k + k0 + ak
            a_tile[ak, am] = a[unsafe_offset=a_base + a_index] if m0 + am < big_m and k0 + ak < k_end else Float32(0)
            var bn = e % BN
            var bk = e // BN
            var b_index = (k0 + bk) * big_n + n0 + bn
            b_tile[bk, bn] = b[unsafe_offset=b_base + b_index] if k0 + bk < k_end and n0 + bn < big_n else Float32(0)
        barrier()
        comptime for kk in range(BK):
            comptime for i in range(TM):
                a_frag[i] = a_tile[kk, ty * TM + i]
            comptime for j in range(TN):
                b_frag[j] = b_tile[kk, tx * TN + j]
            comptime for i in range(TM):
                comptime for j in range(TN):
                    acc[i * TN + j] = fma(a_frag[i], b_frag[j], acc[i * TN + j])
        barrier()
    comptime for i in range(TM):
        comptime for j in range(TN):
            var row = m0 + ty * TM + i
            var col = n0 + tx * TN + j
            if row < big_m and col < big_n:
                var value = acc[i * TN + j]
                comptime if triangle == UPPER:
                    value = value if col >= row else Float32(0)
                comptime if triangle == LOWER:
                    value = value if col <= row else Float32(0)
                c[unsafe_offset=c_base + row * big_n + col] = value


def padded(n: Int, block: Int) -> Int:
    comptime if get_gpu_target().is_apple_gpu():
        return ceildiv(n, block) * block
    else:
        return n
