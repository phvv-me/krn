"""Products of tiles of 16 rows held in the registers of a SIMD-group, as Metal's `matmul2d` on cooperative tensors."""

from ...frontend.declarations import native_only
from ...types.numbers.floating import bf16, f16, f32
from ...types.numbers.integer import u32
from ...types.numbers.scalar import Scalar

type CooperativeTensor[E: Scalar] = list[E]


def matmul2d_m16[E: (f16, bf16, f32)](
    a: E, b: E, strides: tuple[u32, u32], rows: tuple[u32, u32], n: int, k: int
) -> CooperativeTensor[f32]:
    """`a @ b.T` of 16 and `n` rows of `k` elements, which `a` and `b` name by their first element in memory.

    `strides` are the elements from one row to the next and `rows` the rows of each tile that exist, past which nothing
    is read. Every lane of the SIMD-group calls it and takes `n / 2` elements of the result, `n` a multiple of 16, at
    the places `matmul2d_m16_place` tells. An M5 runs it on its matrix cores. The portable form is `@`."""
    native_only("krn.lang.apple.matmul2d_m16")


def matmul2d_m16_add[E: (f16, bf16, f32)](
    c: CooperativeTensor[f32], a: CooperativeTensor[E], b: E, stride: u32, extents: tuple[u32, u32], n: int, k: int
) -> CooperativeTensor[f32]:
    """`c + a @ b`, with 16 rows of `k` elements of `a` in registers and `k` rows of `n` elements of `b` in memory.

    `extents` are the rows and the columns of `b` that exist, `stride` its elements from one row to the next."""
    native_only("krn.lang.apple.matmul2d_m16_add")


def matmul2d_m16_max_rows[E: (f16, bf16, f32)](x: CooperativeTensor[f32], like: E, n: int, k: int) -> tuple[f32, f32]:
    """The largest element of each of the two rows the lane holds a part of, its lower row first.

    `x` is the result of the product of these `n` and `k` whose tiles hold elements like `like`, and every lane of the
    SIMD-group calls it."""
    native_only("krn.lang.apple.matmul2d_m16_max_rows")


def matmul2d_m16_place[E: (f16, bf16, f32)](like: E, slot: int, n: int, k: int) -> tuple[u32, u32]:
    """The row and the column of element `slot` of the lane's part of a product, as the device lays it out.

    A lane holds parts of two rows, one of the first eight and the one eight below it. An M5 lays out a product of
    tiles that its matrix cores take unlike one of float32, so `like` is any value of the type of the tiles."""
    native_only("krn.lang.apple.matmul2d_m16_place")


def matmul2d_m16_sum_rows[E: (f16, bf16, f32)](x: CooperativeTensor[f32], like: E, n: int, k: int) -> tuple[f32, f32]:
    """The sum of each of the two rows the lane holds a part of, its lower row first, as `matmul2d_m16_max_rows`."""
    native_only("krn.lang.apple.matmul2d_m16_sum_rows")
