"""Shared by 29 Mojo versions of the leaderboard: fragment, fragment_shared, store_shared."""

from std.ffi import external_call
from std.memory import AddressSpace

comptime FRAG_T = SIMD[DType.float32, 64]


def fragment(src: Pointer[Float32, MutAnyOrigin], ld: Int, x: Int, y: Int) -> FRAG_T:
    var device = src.address_space_cast[AddressSpace.GLOBAL]()
    return external_call["air.simdgroup_matrix_8x8_load.v64f32.p1f32", FRAG_T](
        device, SIMD[DType.int64, 2](Int64(8), Int64(ld)), SIMD[DType.int64, 2](Int64(ld), Int64(1)),
        SIMD[DType.int64, 2](Int64(x), Int64(y))
    )


def fragment_shared(src: Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED], ld: Int, x: Int, y: Int) -> FRAG_T:
    return external_call["air.simdgroup_matrix_8x8_load.v64f32.p3f32", FRAG_T](
        src, SIMD[DType.int64, 2](Int64(ld), Int64(8)), SIMD[DType.int64, 2](Int64(1), Int64(ld)),
        SIMD[DType.int64, 2](Int64(x), Int64(y))
    )


def store_shared(frag: FRAG_T, dst: Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED], ld: Int, x: Int, y: Int):
    external_call["air.simdgroup_matrix_8x8_store.v64f32.p3f32", NoneType](
        frag, dst, SIMD[DType.int64, 2](Int64(8), Int64(ld)), SIMD[DType.int64, 2](Int64(ld), Int64(1)),
        SIMD[DType.int64, 2](Int64(x), Int64(y))
    )
