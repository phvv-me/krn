"""Shared by 2 Mojo versions of the leaderboard: simd_triangle, store_shared."""

from layout import row_major
from layout.tile_tensor import stack_allocation
from max.gpu import block_idx, thread_idx
from max.gpu.sync import barrier
from shared_multiply_accumulate import multiply_accumulate
from shared_store_fragment import fragment
from std.ffi import external_call
from std.memory import AddressSpace

comptime BLOCK = 64
comptime SUB = 32
comptime FRAG = 8
comptime FRAG_T = SIMD[DType.float32, 64]


def store_shared(frag: FRAG_T, dst: Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED], ld: Int, x: Int, y: Int):
    external_call["air.simdgroup_matrix_8x8_store.v64f32.p3f32", NoneType](
        frag, dst, SIMD[DType.int64, 2](Int64(FRAG), Int64(ld)), SIMD[DType.int64, 2](Int64(ld), Int64(1)),
        SIMD[DType.int64, 2](Int64(x), Int64(y))
    )


def simd_triangle[upper: Bool](
    lda: Int64, ldc: Int64, kp: Int64,
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    c: Pointer[Float32, MutAnyOrigin],
):
    var sg = Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    var n0 = Int(block_idx.x) * BLOCK + SUB * (sg % 2)
    var m0 = Int(block_idx.y) * BLOCK + SUB * (sg // 2)
    var ka = Int(lda)
    var nc = Int(ldc)
    var k_end = Int(kp)
    var block_n = Int(block_idx.x) * BLOCK
    var block_m = Int(block_idx.y) * BLOCK
    comptime if upper:
        if block_n + BLOCK <= block_m:
            k_end = 0
    else:
        if block_m + BLOCK <= block_n:
            k_end = 0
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
    for k in range(0, k_end, FRAG):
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
    var scratch = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[8, 32]())
    var sp = scratch.ptr
    store_shared(c00, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 0 + ii
        var col = n0 + 0 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c10, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 0 + ii
        var col = n0 + 8 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c20, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 0 + ii
        var col = n0 + 16 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c30, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 0 + ii
        var col = n0 + 24 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c01, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 8 + ii
        var col = n0 + 0 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c11, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 8 + ii
        var col = n0 + 8 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c21, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 8 + ii
        var col = n0 + 16 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c31, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 8 + ii
        var col = n0 + 24 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c02, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 16 + ii
        var col = n0 + 0 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c12, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 16 + ii
        var col = n0 + 8 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c22, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 16 + ii
        var col = n0 + 16 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c32, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 16 + ii
        var col = n0 + 24 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c03, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 24 + ii
        var col = n0 + 0 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c13, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 24 + ii
        var col = n0 + 8 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c23, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 24 + ii
        var col = n0 + 16 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
    store_shared(c33, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var row = m0 + 24 + ii
        var col = n0 + 24 + jj
        var value = sp[unsafe_offset=ii * 32 + 8 * sg + jj]
        comptime if upper:
            c[unsafe_offset=row * nc + col] = value if col >= row else Float32(0)
        else:
            c[unsafe_offset=row * nc + col] = value if col <= row else Float32(0)
    barrier()
