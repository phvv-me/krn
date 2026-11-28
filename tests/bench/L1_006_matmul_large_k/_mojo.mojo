"""KernelBench level 1, problem 6 in Mojo on Apple GPUs: C = A @ B of float32 matrices. Four simdgroups per threadgroup in a 2 by 2 arrangement, each
owning a 32 by 32 block of C as 4 by 4 accumulators of 8 by 8 simdgroup matrices, K walked in steps of 8 with the fragments loaded straight from
device memory. Setup zero-pads the inputs, so the kernel has no guards. Other targets run the register-tile form on unpadded inputs."""

from std.ffi import external_call
from std.math import abs, ceildiv, fma
from std.memory import AddressSpace
from std.sys import size_of
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.host.info import get_gpu_target
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation

comptime BLOCK = 64
comptime SUB = 32
comptime FRAG = 8
comptime THREADS = 128
comptime FRAG_T = SIMD[DType.float32, 64]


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
    var a_tile = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[BK, BM]())
    var b_tile = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[BK, BN]())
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


def fragment(src: Pointer[Float32, MutAnyOrigin], ld: Int, x: Int, y: Int) -> FRAG_T:
    var device = src.address_space_cast[AddressSpace.GLOBAL]()
    return external_call["air.simdgroup_matrix_8x8_load.v64f32.p1f32", FRAG_T](
        device, SIMD[DType.int64, 2](Int64(FRAG), Int64(ld)), SIMD[DType.int64, 2](Int64(ld), Int64(1)), SIMD[DType.int64, 2](Int64(x), Int64(y))
    )


def store_fragment(frag: FRAG_T, dst: Pointer[Float32, MutAnyOrigin], ld: Int, x: Int, y: Int):
    var device = dst.address_space_cast[AddressSpace.GLOBAL]()
    external_call["air.simdgroup_matrix_8x8_store.v64f32.p1f32", NoneType](
        frag, device, SIMD[DType.int64, 2](Int64(FRAG), Int64(ld)), SIMD[DType.int64, 2](Int64(ld), Int64(1)), SIMD[DType.int64, 2](Int64(x), Int64(y))
    )


def multiply_accumulate(a: FRAG_T, b: FRAG_T, c: FRAG_T) -> FRAG_T:
    return external_call["air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32", FRAG_T](a, b, c)


def simd_matmul(
    lda: Int64, ldc: Int64, kp: Int64, k_slice: Int64, c_slot: Int64,
    a: Pointer[Float32, MutAnyOrigin], b: Pointer[Float32, MutAnyOrigin], c: Pointer[Float32, MutAnyOrigin],
):
    var split = Int(block_idx.z)
    var c_base = c + split * Int(c_slot)
    var k_begin = split * Int(k_slice)
    var k_end = min(Int(kp), k_begin + Int(k_slice))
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
    for k in range(k_begin, k_end, FRAG):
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
    store_fragment(c00, c_base, nc, m0, n0)
    store_fragment(c10, c_base, nc, m0, n0 + FRAG)
    store_fragment(c20, c_base, nc, m0, n0 + 2 * FRAG)
    store_fragment(c30, c_base, nc, m0, n0 + 3 * FRAG)
    store_fragment(c01, c_base, nc, m0 + FRAG, n0)
    store_fragment(c11, c_base, nc, m0 + FRAG, n0 + FRAG)
    store_fragment(c21, c_base, nc, m0 + FRAG, n0 + 2 * FRAG)
    store_fragment(c31, c_base, nc, m0 + FRAG, n0 + 3 * FRAG)
    store_fragment(c02, c_base, nc, m0 + 2 * FRAG, n0)
    store_fragment(c12, c_base, nc, m0 + 2 * FRAG, n0 + FRAG)
    store_fragment(c22, c_base, nc, m0 + 2 * FRAG, n0 + 2 * FRAG)
    store_fragment(c32, c_base, nc, m0 + 2 * FRAG, n0 + 3 * FRAG)
    store_fragment(c03, c_base, nc, m0 + 3 * FRAG, n0)
    store_fragment(c13, c_base, nc, m0 + 3 * FRAG, n0 + FRAG)
    store_fragment(c23, c_base, nc, m0 + 3 * FRAG, n0 + 2 * FRAG)
    store_fragment(c33, c_base, nc, m0 + 3 * FRAG, n0 + 3 * FRAG)


def sum_splits(count: Int64, splits: Int64, partials: Pointer[Float32, MutAnyOrigin], c: Pointer[Float32, MutAnyOrigin]):
    var i = Int(block_idx.x) * 256 + Int(thread_idx.x)
    if i < Int(count):
        var total = Float32(0)
        for s in range(Int(splits)):
            total += partials[unsafe_offset=s * Int(count) + i]
        c[unsafe_offset=i] = total


comptime SPLITS = 64


def load[dtype: DType](path: String, count: Int) raises -> List[Scalar[dtype]]:
    var values = List[Scalar[dtype]](length=count, fill=Scalar[dtype](0))
    comptime CHUNK = 1 << 26  # elements per read: macOS refuses a single read of 2 GiB or more
    with open(path, "r") as file:
        var start = 0
        while start < count:
            var stop = min(start + CHUNK, count)
            _ = file.read(Span(values)[start:stop])
            start = stop
    return values^


def store[dtype: DType](path: String, values: List[Scalar[dtype]]) raises:
    var bytes = Span[UInt8](unsafe_ptr=values.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(values) * size_of[dtype]())
    comptime CHUNK = 1 << 30  # bytes per write: macOS refuses a single write of 2 GiB or more
    with open(path, "w") as file:
        var start = 0
        while start < len(bytes):
            var stop = min(start + CHUNK, len(bytes))
            file.write_bytes(bytes[start:stop])
            start = stop


struct Job:
    var ctx: DeviceContext
    var m: Int
    var n: Int
    var k: Int
    var mp: Int
    var np: Int
    var kp: Int
    var c: List[Float32]
    var dev_a: DeviceBuffer[DType.float32]
    var dev_b: DeviceBuffer[DType.float32]
    var dev_c: DeviceBuffer[DType.float32]
    var dev_partials: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.m = Int(String(constants["m"]))
        self.n = Int(String(constants["n"]))
        self.k = Int(String(constants["k"]))
        self.mp = padded(self.m, BLOCK)
        self.np = padded(self.n, BLOCK)
        self.kp = padded(self.k, FRAG)
        self.dev_a = self.ctx.enqueue_create_buffer[DType.float32](self.mp * self.kp)
        self.dev_b = self.ctx.enqueue_create_buffer[DType.float32](self.kp * self.np)
        self.dev_c = self.ctx.enqueue_create_buffer[DType.float32](self.mp * self.np)
        self.dev_partials = self.ctx.enqueue_create_buffer[DType.float32](SPLITS * self.mp * self.np)
        self.c = List[Float32](length=self.m * self.n, fill=Float32(0))
        var a = load[DType.float32](work + "/in/a.bin", self.m * self.k)
        var b = load[DType.float32](work + "/in/b.bin", self.k * self.n)
        var pa = List[Float32](length=self.mp * self.kp, fill=Float32(0))
        for row in range(self.m):
            for col in range(self.k):
                pa[row * self.kp + col] = a[row * self.k + col]
        var pb = List[Float32](length=self.kp * self.np, fill=Float32(0))
        for row in range(self.k):
            for col in range(self.n):
                pb[row * self.np + col] = b[row * self.n + col]
        self.ctx.enqueue_copy(dst_buf=self.dev_a, src_ptr=pa.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_b, src_ptr=pb.unsafe_ptr())
        self.ctx.synchronize()
        _ = a^
        _ = b^
        _ = pa^
        _ = pb^

    def launch(mut self) raises:
        comptime if get_gpu_target().is_apple_gpu():
            var k_slice = ceildiv(ceildiv(self.kp, SPLITS), FRAG) * FRAG
            self.ctx.enqueue_function[simd_matmul](
                Int64(self.kp), Int64(self.np), Int64(self.kp), Int64(k_slice), Int64(self.mp * self.np),
                self.dev_a, self.dev_b, self.dev_partials,
                grid_dim=(self.np // BLOCK, self.mp // BLOCK, SPLITS), block_dim=THREADS,
            )
            self.ctx.enqueue_function[sum_splits](
                Int64(self.mp * self.np), Int64(SPLITS), self.dev_partials, self.dev_c,
                grid_dim=ceildiv(self.mp * self.np, 256), block_dim=256,
            )
        else:
            self.ctx.enqueue_function[matmul[False, FULL]](
                Int64(self.m), Int64(self.n), Int64(self.k), Int64(ceildiv(self.k, SPLITS)), Int64(SPLITS),
                self.dev_a, self.dev_b, self.dev_partials,
                grid_dim=(ceildiv(self.n, BN), ceildiv(self.m, BM), SPLITS), block_dim=(REG_THREADS, REG_THREADS),
            )
            self.ctx.enqueue_function[sum_splits](
                Int64(self.m * self.n), Int64(SPLITS), self.dev_partials, self.dev_c,
                grid_dim=ceildiv(self.m * self.n, REG_THREADS * REG_THREADS), block_dim=REG_THREADS * REG_THREADS,
            )

    def write_outputs(mut self, work: String) raises:
        var padded = List[Float32](length=self.mp * self.np, fill=Float32(0))
        self.ctx.enqueue_copy(dst_ptr=padded.unsafe_ptr(), src_buf=self.dev_c)
        self.ctx.synchronize()
        for row in range(self.m):
            for col in range(self.n):
                self.c[row * self.n + col] = padded[row * self.np + col]
        store(work + "/out/c.bin", self.c)
