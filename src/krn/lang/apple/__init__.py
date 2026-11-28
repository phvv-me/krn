"""Apple's GPU instructions that have no portable form, one function per Metal Shading Language instruction, spelled as
Metal spells it.

Each is the instruction itself: an Apple device runs it, and every other target refuses the call by name. A name here is
the name of the legal node that carries it through the compiler (`apple.simd_sum` is `simd_sum`), so a kernel that
writes one pins that instruction, and a kernel that writes the portable form (`warp.sum`, `@`) lets the compiler
pick the same instruction where the target has it. The simdgroup is 32 lanes wide on every Apple GPU.

The lane exchanges are `simd_shuffle` and its three delta forms, `simd_ballot`, `simd_sum` and
`simd_prefix_exclusive_sum`, with `simdgroup_barrier`. The matrix unit is `SimdgroupMatrix[E]`, an opaque 8x8 block that
a simdgroup holds, with `make_filled_simdgroup_matrix`, `simdgroup_load`, `simdgroup_multiply_accumulate` and
`simdgroup_store`. The approximate functions Metal has are `fast_exp`, `fast_exp2`, `fast_log2`, `fast_sin`, `fast_cos`
and `fast_rsqrt`. The precise math is `krn.math`.
"""

from typing import Literal as L

from ...frontend.declarations import native_only
from ...frontend.tensor import Tensor
from ...types.numbers.floating import f16, f32
from ...types.numbers.integer import Integer, u1, u64
from ...types.numbers.scalar import Scalar


class SimdgroupMatrix[E: (f16, f32)]:
    """An 8x8 block of `E` held by the 32 lanes of one simdgroup, as Metal's `simdgroup_matrix<E, 8, 8>`. It is opaque:
    no lane can read or write an element of it, and the only things to do with one are `make_filled_simdgroup_matrix`,
    `simdgroup_load`, `simdgroup_multiply_accumulate` and `simdgroup_store`. Apple GPUs from the M1 on; bfloat16 has no
    block."""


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
    """The total of `x` over the 32 lanes, in every lane, in one instruction. `x` is an integer of 8, 16 or 32
    bits, which wraps at its width, or an f16 or f32, whose sum is added in the hardware's own order, so it differs in
    the last bits from `warp.sum`'s butterfly under repeatable or portable reproducibility. Apple GPUs."""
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
    when given. Apple GPUs."""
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
    """`e**x` by Metal's fast form of `exp`, a few ulp from `krn.math.exp`, with float32 subnormals flushed. Apple
    GPUs; `krn.fast.exp` is the portable form."""
    native_only("krn.lang.apple.fast_exp")


def fast_exp2(x: f32) -> f32:
    """`2**x` by Metal's fast form of `exp2`. Apple GPUs; `krn.fast.exp2` is the portable form."""
    native_only("krn.lang.apple.fast_exp2")


def fast_log2(x: f32) -> f32:
    """The base-two logarithm by Metal's fast form of `log2`. Apple GPUs; `krn.fast.log2` is the portable form."""
    native_only("krn.lang.apple.fast_log2")


def fast_sin(x: f32) -> f32:
    """The sine by Metal's fast form of `sin`, whose error grows with `|x|`. Apple GPUs; `krn.fast.sin` is the
    portable form."""
    native_only("krn.lang.apple.fast_sin")


def fast_cos(x: f32) -> f32:
    """The cosine by Metal's fast form of `cos`, whose error grows with `|x|`. Apple GPUs; `krn.fast.cos` is the
    portable form."""
    native_only("krn.lang.apple.fast_cos")


def fast_rsqrt(x: f32) -> f32:
    """One over the square root by Metal's fast form of `rsqrt`. Apple GPUs; `krn.fast.rsqrt` is the portable
    form."""
    native_only("krn.lang.apple.fast_rsqrt")
