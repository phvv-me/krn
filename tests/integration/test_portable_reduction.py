import numpy as np
import pytest

import krn
from krn import Blocks, Portable, Reproducibility, Vector, configure, kernel
from krn import types as T
from krn.compiler import capture
from krn.compiler.dtypes import F32
from krn.compiler.numerics import portable_refusal
from krn.errors import CaptureError, TargetError

LANES = 32
WIDTHS = (32, 64, 128)


@kernel
def canonical_sum(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = x.sum()


def canonical_tree(x: np.ndarray) -> np.float32:
    """The canonical sum in float32: lane l folds the elements at l, l+32, ... in order from its first element, then
    lane l + k joins lane l for k = 16, 8, 4, 2, 1. An empty lane is skipped, never added as zero."""
    lanes: list[np.float32 | None] = []
    for lane in range(LANES):
        total: np.float32 | None = None
        for position in range(lane, x.size, LANES):
            value = np.float32(x[position])
            total = value if total is None else np.float32(total + value)
        lanes.append(total)
    half = LANES // 2
    while half >= 1:
        for lane in range(half):
            left, right = lanes[lane], lanes[lane + half]
            lanes[lane] = right if left is None else (left if right is None else np.float32(left + right))
        half //= 2
    return np.float32(0) if lanes[0] is None else lanes[0]


SIZES = (1, 5, 33, 77, 1000)


@pytest.mark.parametrize("size", SIZES)
def test_the_canonical_sum_is_bitwise_equal_across_launch_widths_where_the_target_admits_it(size: int) -> None:
    rng = np.random.default_rng(size)
    x = (rng.standard_normal(size) * 10).astype(np.float32)
    want = canonical_tree(x).view(np.uint32)
    for device in krn.devices():
        with device:
            portable = Portable(targets=(device.target.arch,), dtypes=(T.f32,))
            if capture.canonical_refusal(device.target, F32, "cg.plus") is not None:
                with (
                    configure(reproducibility=Reproducibility.PORTABLE, portable=portable),
                    pytest.raises((CaptureError, TargetError), match=device.target.arch),
                ):
                    canonical_sum(x, np.zeros(1, np.float32), launch=Blocks(1, threads=LANES))
                continue
            for threads in WIDTHS:
                out = np.zeros(1, np.float32)
                with configure(reproducibility=Reproducibility.PORTABLE, portable=portable):
                    canonical_sum(x, out, launch=Blocks(1, threads=threads))
                np.testing.assert_array_equal(
                    out.view(np.uint32), want.reshape(1), err_msg=f"{device} threads {threads}"
                )


def test_a_float_sum_the_target_cannot_repeat_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with device:
            reason = portable_refusal("add", F32, device.target)
            if reason is None:
                continue
            portable = Portable(targets=(device.target.arch,), dtypes=(T.f32,))
            with (
                configure(reproducibility=Reproducibility.PORTABLE, portable=portable),
                pytest.raises((CaptureError, TargetError), match=device.target.arch),
            ):
                canonical_sum(np.ones(8, np.float32), np.zeros(1, np.float32), launch=Blocks(1, threads=LANES))
