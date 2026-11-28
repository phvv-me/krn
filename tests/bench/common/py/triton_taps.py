"""Shared by 17 triton versions of the leaderboard."""

import triton
import triton.language as tl


@triton.jit
def _taps(
    r, KERNEL: tl.constexpr, STRIDE: tl.constexpr, PADDING: tl.constexpr, DILATION: tl.constexpr, STEP: tl.constexpr
):
    """The first kernel tap that reaches output phase `r` along one axis, and how many do: taps u with
    (r + padding - u * dilation) divisible by the stride recur every STEP = stride / gcd(stride, dilation)."""
    first = 0
    found = 0
    for j in tl.static_range(STEP):
        hit = ((r + PADDING - j * DILATION) % STRIDE == 0).to(tl.int32)
        first += j * hit
        found += hit
    return first, found * tl.maximum(KERNEL - first + STEP - 1, 0) // STEP
