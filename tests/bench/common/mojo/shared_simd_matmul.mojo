"""Shared by 9 Mojo versions of the leaderboard: simd_matmul."""

from max.gpu import block_idx, thread_idx
from shared_multiply_accumulate import multiply_accumulate
from shared_store_fragment import fragment, store_fragment

comptime BLOCK = 64
comptime SUB = 32
comptime FRAG = 8
comptime FRAG_T = SIMD[DType.float32, 64]


def simd_matmul(
    lda: Int64, ldc: Int64, kp: Int64,
    a: Pointer[Float32, MutAnyOrigin], b: Pointer[Float32, MutAnyOrigin], c: Pointer[Float32, MutAnyOrigin],
):
    var sg = Int(thread_idx.x) // 32
    var n0 = Int(block_idx.x) * BLOCK + SUB * (sg % 2)
    var m0 = Int(block_idx.y) * BLOCK + SUB * (sg // 2)
    var ka = Int(lda)
    var nc = Int(ldc)
    var c00 = FRAG_T(0)
    var c10 = FRAG_T(0)
    var c20 = FRAG_T(0)
    var c30 = FRAG_T(0)
    var c01 = FRAG_T(0)
    var c11 = FRAG_T(0)
    var c21 = FRAG_T(0)
    var c31 = FRAG_T(0)
    var c02 = FRAG_T(0)
    var c12 = FRAG_T(0)
    var c22 = FRAG_T(0)
    var c32 = FRAG_T(0)
    var c03 = FRAG_T(0)
    var c13 = FRAG_T(0)
    var c23 = FRAG_T(0)
    var c33 = FRAG_T(0)
    for k in range(0, Int(kp), FRAG):
        var b0 = fragment(b, nc, k, n0)
        var b1 = fragment(b, nc, k, n0 + FRAG)
        var b2 = fragment(b, nc, k, n0 + 2 * FRAG)
        var b3 = fragment(b, nc, k, n0 + 3 * FRAG)
        var a0 = fragment(a, ka, m0, k)
        var a1 = fragment(a, ka, m0 + FRAG, k)
        var a2 = fragment(a, ka, m0 + 2 * FRAG, k)
        var a3 = fragment(a, ka, m0 + 3 * FRAG, k)
        c00 = multiply_accumulate(b0, a0, c00)
        c10 = multiply_accumulate(b1, a0, c10)
        c20 = multiply_accumulate(b2, a0, c20)
        c30 = multiply_accumulate(b3, a0, c30)
        c01 = multiply_accumulate(b0, a1, c01)
        c11 = multiply_accumulate(b1, a1, c11)
        c21 = multiply_accumulate(b2, a1, c21)
        c31 = multiply_accumulate(b3, a1, c31)
        c02 = multiply_accumulate(b0, a2, c02)
        c12 = multiply_accumulate(b1, a2, c12)
        c22 = multiply_accumulate(b2, a2, c22)
        c32 = multiply_accumulate(b3, a2, c32)
        c03 = multiply_accumulate(b0, a3, c03)
        c13 = multiply_accumulate(b1, a3, c13)
        c23 = multiply_accumulate(b2, a3, c23)
        c33 = multiply_accumulate(b3, a3, c33)
    store_fragment(c00, c, nc, m0, n0)
    store_fragment(c10, c, nc, m0, n0 + FRAG)
    store_fragment(c20, c, nc, m0, n0 + 2 * FRAG)
    store_fragment(c30, c, nc, m0, n0 + 3 * FRAG)
    store_fragment(c01, c, nc, m0 + FRAG, n0)
    store_fragment(c11, c, nc, m0 + FRAG, n0 + FRAG)
    store_fragment(c21, c, nc, m0 + FRAG, n0 + 2 * FRAG)
    store_fragment(c31, c, nc, m0 + FRAG, n0 + 3 * FRAG)
    store_fragment(c02, c, nc, m0 + 2 * FRAG, n0)
    store_fragment(c12, c, nc, m0 + 2 * FRAG, n0 + FRAG)
    store_fragment(c22, c, nc, m0 + 2 * FRAG, n0 + 2 * FRAG)
    store_fragment(c32, c, nc, m0 + 2 * FRAG, n0 + 3 * FRAG)
    store_fragment(c03, c, nc, m0 + 3 * FRAG, n0)
    store_fragment(c13, c, nc, m0 + 3 * FRAG, n0 + FRAG)
    store_fragment(c23, c, nc, m0 + 3 * FRAG, n0 + 2 * FRAG)
    store_fragment(c33, c, nc, m0 + 3 * FRAG, n0 + 3 * FRAG)
