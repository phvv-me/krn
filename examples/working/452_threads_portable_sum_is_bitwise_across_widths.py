"""A float32 sum with the same bits at every launch width, under reproducibility=portable, and the refusals named

`x.sum()` in a kernel is the canonical tree under portable reproducibility: a fixed 32-lane tree over the logical
positions of the tensor. Logical lane `l` folds the elements at positions l, l + 32, l + 64, ... in order, starting
from its first element, and the lanes then halve, lane `l` joining lane `l + k` for k = 16, 8, 4, 2 and 1. The tree
depends on positions, not on the launch, so 32, 64 and 128 threads give the same bits, and those bits equal a float32
NumPy run of the same tree. A device whose numerics cannot repeat the tree bit for bit refuses it by name before any
value is returned. Which devices admit it is decided by `canonical_refusal`, the same admission the kernel applies:
Apple flushes float32 subnormals in its add and refuses, while the CPU runs the staged software tree and admits. Each
device logs one line, with the refusal text or the value that every launch width agrees on.

Milestone: 4
Topics: canonical reduction order, portable reproducibility, launch width, refusals
Needs: 420_threads_reduce_a_block_through_shared_memory
"""

import logging

import numpy as np

import krn
from krn import Blocks, Portable, Reproducibility, Vector, configure, kernel
from krn import types as T
from krn.compiler.capture import canonical_refusal
from krn.compiler.dtypes import F32
from krn.errors import CaptureError, TargetError

log = logging.getLogger("452_threads_portable_sum_is_bitwise_across_widths")

LANES = 32
WIDTHS = (32, 64, 128)


@kernel
def portable_sum(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = x.sum()


def canonical_tree(x: np.ndarray) -> np.float32:
    """The canonical sum in float32: lane l folds its elements in order from its first element, then lane l + k joins
    lane l for k = 16, 8, 4, 2, 1. An empty lane is skipped, never added as zero."""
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


def main() -> None:
    rng = np.random.default_rng(452)
    x = (rng.standard_normal(1000) * 10).astype(np.float32)
    want = canonical_tree(x)
    for device in krn.devices():
        with device:
            arch = device.target.arch
            portable = Portable(targets=(arch,), dtypes=(T.f32,))
            admission = canonical_refusal(device.target, F32, "cg.plus")
            try:
                with configure(reproducibility=Reproducibility.PORTABLE, portable=portable):
                    values = []
                    for threads in WIDTHS:
                        out = np.zeros(1, np.float32)
                        portable_sum(x, out, launch=Blocks(1, threads=threads))
                        values.append(out[0])
            except (CaptureError, TargetError) as refusal:
                assert admission is not None, f"{arch}: refused although the canonical sum is admitted: {refusal}"
                assert "reproducibility=portable" in str(refusal), f"{arch}: refused without naming the portable mode"
                log.info("[device %s] portable sum refused by name: %s", arch, str(refusal).splitlines()[0])
                continue
            assert admission is None, f"{arch}: admitted although canonical_refusal gives: {admission}"
            bits = {int(np.float32(value).view(np.uint32)) for value in values}
            assert len(bits) == 1, f"{arch}: widths {WIDTHS} give different bits: {values}"
            assert values[0] == want, f"{arch}: widths {WIDTHS} gave {values[0]!r}, the canonical tree gives {want!r}"
            log.info("[device %s] bitwise equal at threads %s: %r equals the canonical tree", arch, WIDTHS, values[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
