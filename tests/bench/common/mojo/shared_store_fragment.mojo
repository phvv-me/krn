"""Shared by 14 Mojo versions of the leaderboard: fragment, store_fragment."""

from std.ffi import external_call
from std.memory import AddressSpace

comptime FRAG = 8
comptime FRAG_T = SIMD[DType.float32, 64]


def fragment(src: Pointer[Float32, MutAnyOrigin], ld: Int, x: Int, y: Int) -> FRAG_T:
    var device = src.unsafe_address_space_cast[AddressSpace.global]()
    return external_call["air.simdgroup_matrix_8x8_load.v64f32.p1f32", FRAG_T](
        device, SIMD[DType.int64, 2](Int64(FRAG), Int64(ld)), SIMD[DType.int64, 2](Int64(ld), Int64(1)), SIMD[DType.int64, 2](Int64(x), Int64(y))
    )


def store_fragment(frag: FRAG_T, dst: Pointer[Float32, MutAnyOrigin], ld: Int, x: Int, y: Int):
    var device = dst.unsafe_address_space_cast[AddressSpace.global]()
    external_call["air.simdgroup_matrix_8x8_store.v64f32.p1f32", NoneType](
        frag, device, SIMD[DType.int64, 2](Int64(FRAG), Int64(ld)), SIMD[DType.int64, 2](Int64(ld), Int64(1)), SIMD[DType.int64, 2](Int64(x), Int64(y))
    )
