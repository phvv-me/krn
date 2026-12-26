from typing import Literal as L

from ...frontend.declarations import native_only
from ...frontend.tensor import Tensor
from ...types.numbers.floating import f16, f32
from ...types.numbers.integer import Integer, u1, u64
from ...types.numbers.scalar import Scalar
from .cooperative import CooperativeTensor as CooperativeTensor
from .cooperative import matmul2d_m16 as matmul2d_m16
from .cooperative import matmul2d_m16_add as matmul2d_m16_add
from .cooperative import matmul2d_m16_max_rows as matmul2d_m16_max_rows
from .cooperative import matmul2d_m16_place as matmul2d_m16_place
from .cooperative import matmul2d_m16_sum_rows as matmul2d_m16_sum_rows


class SimdgroupMatrix[E: (f16, f32)]:
    """An 8x8 block of `E` held by the 32 lanes of one simdgroup, as Metal's `simdgroup_matrix<E, 8, 8>`."""


def simd_shuffle[T: Scalar](x: T, lane: int | Integer) -> T:
    """The `x` of lane `lane` of the simdgroup, in every lane: a broadcast when every lane names the same one. A lane
    past 31 is taken modulo 32. Apple GPUs; the portable form is `warp.shfl`."""
    native_only("krn.lang.apple.simd_shuffle")


def simd_shuffle_up[T: Scalar](x: T, delta: int | Integer) -> T:
    """The `x` of the lane `delta` below this one; a lane with no such lane keeps its own `x`. `delta` is one value for
    the whole simdgroup. Apple GPUs; the portable form is `warp.shfl_up`."""
    native_only("krn.lang.apple.simd_shuffle_up")


def simd_shuffle_down[T: Scalar](x: T, delta: int | Integer) -> T:
    """The `x` of the lane `delta` above this one; a lane with no such lane keeps its own `x`. `delta` is one value for
    the whole simdgroup. Apple GPUs; the portable form is `warp.shfl_down`."""
    native_only("krn.lang.apple.simd_shuffle_down")


def simd_shuffle_xor[T: Scalar](x: T, mask: int | Integer) -> T:
    """The `x` of the lane whose index is this lane's xor `mask`, a butterfly. `mask` is one value for the whole
    simdgroup. Apple GPUs; the portable form is `warp.shfl_xor`."""
    native_only("krn.lang.apple.simd_shuffle_xor")


def simd_ballot(pred: u1 | bool) -> u64:
    """A mask with bit `i` set where lane `i` of the simdgroup has `pred` true, over all 32 lanes: a partial member mask
    has no form here. Apple GPUs; the portable form is `warp.ballot`."""
    native_only("krn.lang.apple.simd_ballot")


def simd_sum[T: Scalar](x: T) -> T:
    """The total of `x` over the 32 lanes, in every lane, in one instruction."""
    native_only("krn.lang.apple.simd_sum")


def simd_prefix_exclusive_sum[T: Integer](x: T) -> T:
    """Lane `i` takes the sum of `x` over the lanes below it, and lane 0 takes 0. `x` is an integer of 8, 16 or 32
    bits. Apple GPUs; the portable form is `warp.exclusive_sum`."""
    native_only("krn.lang.apple.simd_prefix_exclusive_sum")


def simdgroup_barrier() -> None:
    """Waits until every lane of the simdgroup has reached it, ordering the device and threadgroup memory its lanes
    wrote. It takes no member mask: a call under a divergent branch that leaves lanes out never returns. Apple GPUs."""
    native_only("krn.lang.apple.simdgroup_barrier")


def make_filled_simdgroup_matrix[E: (f16, f32)](value: E) -> SimdgroupMatrix[E]:
    """The block with `value` in every element, as Metal's `make_filled_simdgroup_matrix<E, 8, 8>`: the zero block
    starts an accumulator. Apple GPUs."""
    native_only("krn.lang.apple.make_filled_simdgroup_matrix")


def simdgroup_load[E: (f16, f32)](src: Tensor[E, L[2]], stride: int | None = None) -> SimdgroupMatrix[E]:
    """The 8x8 block whose element (r, c) is `src[r, c]`, read from device or block-shared memory with no staging and no
    barrier. `stride` is the elements from one row to the next, read from `src` when left out and checked against it
    when given."""
    native_only("krn.lang.apple.simdgroup_load")


def simdgroup_multiply_accumulate[E: (f16, f32)](
    a: SimdgroupMatrix[E], b: SimdgroupMatrix[E], c: SimdgroupMatrix[f32]
) -> SimdgroupMatrix[f32]:
    """`a @ b + c` of 8x8 blocks, accumulated in f32. The sum of an f32 `E` is in the matrix unit's own order, so it
    differs in the last bits from the fma fold under repeatable or portable reproducibility. Apple GPUs."""
    native_only("krn.lang.apple.simdgroup_multiply_accumulate")


def simdgroup_store(m: SimdgroupMatrix[f32], dst: Tensor[f32, L[2]], stride: int | None = None) -> None:
    """Writes the block `m` so that `dst[r, c]` is its element (r, c), to device or block-shared memory. `stride` is the
    elements from one row to the next, read from `dst` when left out and checked against it when given. Apple GPUs."""
    native_only("krn.lang.apple.simdgroup_store")


def fast_exp(x: f32) -> f32:
    """`e**x` by Metal's fast form of `exp`, with float32 subnormals flushed. Apple GPUs; `krn.math.exp` picks it."""
    native_only("krn.lang.apple.fast_exp")


def fast_exp2(x: f32) -> f32:
    """`2**x` by Metal's fast form of `exp2`. Apple GPUs; `krn.math.exp2` picks it."""
    native_only("krn.lang.apple.fast_exp2")


def fast_log2(x: f32) -> f32:
    """The base-two logarithm by Metal's fast form of `log2`. Apple GPUs; `krn.math.log2` picks it."""
    native_only("krn.lang.apple.fast_log2")


def fast_sin(x: f32) -> f32:
    """The sine by Metal's fast form of `sin`, right for `|x|` below 2**14. Apple GPUs; `krn.math.sin` with
    `method="approx"` picks it."""
    native_only("krn.lang.apple.fast_sin")


def fast_cos(x: f32) -> f32:
    """The cosine by Metal's fast form of `cos`, right for `|x|` below 2**14. Apple GPUs; `krn.math.cos` with
    `method="approx"` picks it."""
    native_only("krn.lang.apple.fast_cos")


def fast_tan(x: f32) -> f32:
    """The tangent by Metal's fast form of `tan`, right for `|x|` below 2**14. Apple GPUs; `krn.math.tan` with
    `method="approx"` picks it."""
    native_only("krn.lang.apple.fast_tan")


def fast_recip(x: f32) -> f32:
    """One over `x` by Metal's fast division. Apple GPUs; `krn.math.recip` with `method="approx"` picks it."""
    native_only("krn.lang.apple.fast_recip")


def fast_rsqrt(x: f32) -> f32:
    """One over the square root by Metal's fast form of `rsqrt`. Apple GPUs; `krn.math.rsqrt` picks it."""
    native_only("krn.lang.apple.fast_rsqrt")


def fast_sqrt(x: f32) -> f32:
    """The square root by Metal's fast form of `sqrt`. Apple GPUs; `krn.math.sqrt` with `method="approx"` picks it."""
    native_only("krn.lang.apple.fast_sqrt")
