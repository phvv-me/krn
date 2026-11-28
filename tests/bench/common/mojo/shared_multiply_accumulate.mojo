"""Shared by 43 Mojo versions of the leaderboard: multiply_accumulate."""

from std.ffi import external_call

comptime FRAG_T = SIMD[DType.float32, 64]


def multiply_accumulate(a: FRAG_T, b: FRAG_T, c: FRAG_T) -> FRAG_T:
    return external_call["air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32", FRAG_T](a, b, c)
