"""2:4 structured sparsity: keep the two largest of every four weights, record where they were, and multiply with them

Within each group of four consecutive weights in a row, the two largest magnitudes are kept, and their positions within
the group are stored as 2-bit codes beside the values. `prune_24` ranks the four magnitudes of a group in a few
comparisons, and a tie goes to the earlier position, so the kept set is the one NumPy's stable sort keeps. `spmv_24`
multiplies with the packed form: each kept value meets the entry of the dense vector that its code names, and the row
sum is one `fma` per kept value. The packed values, their codes and the product are checked against NumPy on the
device, the codes exactly and the rest with a tolerance of 1e-4. The example builds its own data.

Milestone: 10
Topics: structured sparsity, packed codes, ranking with ties, fused multiply-add
Needs: 700_workloads_multiply_sparse_formats
"""

import logging

import numpy as np

import krn
from krn import Matrix, Vector, items, kernel, math, struct
from krn import types as T

log = logging.getLogger("710_workloads_prune_to_2_4_sparsity")


@struct
class Packed24:
    """2:4 structured sparsity: two values kept of every four, and where in the group of four each one sat."""

    values: Matrix[T.f32]
    where: Matrix[T.u8]


@kernel
def beats(a: T.f32, b: T.f32, tie: T.u1) -> T.u32:
    """1 when `a` outranks `b`: larger, or equal when `tie` says the earlier position wins."""
    return T.u32(a > b or (a == b and tie))


@kernel
def prune_24(weights: Matrix[T.f32], packed: Packed24) -> None:
    """Keep the two largest magnitudes of every group of four along a row, and say where they were."""
    groups = weights.shape[1] // 4
    for t in items(weights.shape[0] * groups):
        i, group = divmod(t, groups)
        base = group * 4
        a0 = abs(weights[i, base])
        a1 = abs(weights[i, base + 1])
        a2 = abs(weights[i, base + 2])
        a3 = abs(weights[i, base + 3])
        keep0 = beats(a0, a1, T.u1(True)) + beats(a0, a2, T.u1(True)) + beats(a0, a3, T.u1(True)) > 1
        keep1 = beats(a1, a0, T.u1(False)) + beats(a1, a2, T.u1(True)) + beats(a1, a3, T.u1(True)) > 1
        keep2 = beats(a2, a0, T.u1(False)) + beats(a2, a1, T.u1(False)) + beats(a2, a3, T.u1(True)) > 1
        keep3 = beats(a3, a0, T.u1(False)) + beats(a3, a1, T.u1(False)) + beats(a3, a2, T.u1(False)) > 1
        first = 0 if keep0 else (1 if keep1 else 2)
        second = 3 if keep3 else (2 if keep2 else 1)
        packed.values[i, group * 2] = weights[i, base + first]
        packed.values[i, group * 2 + 1] = weights[i, base + second]
        packed.where[i, group * 2] = T.u8(first)
        packed.where[i, group * 2 + 1] = T.u8(second)


@kernel
def spmv_24(packed: Packed24, x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(y.shape[0]):
        total = T.f32(0)
        for k in range(packed.values.shape[1]):
            total = math.fma(packed.values[i, k], x[k // 2 * 4 + T.u32(packed.where[i, k])], total)
        y[i] = total


def prune_reference(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The 2:4 pruning by its definition: per group of four keep the two largest magnitudes, in position order."""
    groups = matrix.reshape(matrix.shape[0], -1, 4)
    keep = np.sort(np.argsort(-np.abs(groups), axis=2, kind="stable")[:, :, :2], axis=2)
    values = np.take_along_axis(groups, keep, axis=2).reshape(matrix.shape[0], -1)
    pruned = np.zeros_like(groups)
    np.put_along_axis(pruned, keep, np.take_along_axis(groups, keep, axis=2), axis=2)
    return values, keep.reshape(matrix.shape[0], -1).astype(np.uint8), pruned.reshape(matrix.shape)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(7)  # seed 7, this example's own data
    weights = rng.standard_normal((16, 32)).astype(np.float32)
    packed_values, packed_where, pruned = prune_reference(weights)

    packed = Packed24(krn.tensor(np.zeros((16, 16), np.float32)), krn.tensor(np.zeros((16, 16), np.uint8)))
    prune_24[device](weights, packed)
    np.testing.assert_allclose(packed.values.numpy(), packed_values, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(packed.where.numpy(), packed_where)
    log.info("%s 16x32 weights pruned to 2:4: values agree with numpy, and every code names the kept position", level)

    v = rng.standard_normal(32).astype(np.float32)
    out = np.zeros(16, np.float32)
    spmv_24[device](packed, v, out)
    np.testing.assert_allclose(out, pruned @ v, rtol=1e-4, atol=1e-4)
    log.info("%s the packed 2:4 product agrees with numpy on the pruned matrix", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
