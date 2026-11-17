"""Sparse vectors as kernels of a few lines: gather, scatter, axpy and a dot product into one cell

A sparse vector is two dense vectors, the positions of its entries and their values. `gather` reads a dense vector at
the positions into the values, `scatter` writes the values back at the positions, and `axpy` adds `alpha` times the
sparse vector into the dense one with one `fma` per entry. The positions of a sparse vector are distinct, so no two
threads of `axpy` meet in a cell. `spvv` is the one kernel where threads share a cell, which the atomic add orders. Each
step is checked against NumPy on the device with a tolerance of 1e-4. The example builds its own data.

Milestone: 10
Topics: sparse vectors, gather, scatter, atomics, fused multiply-add
Needs: 400_threads_update_memory_with_atomics
"""

import logging

import numpy as np

import krn
from krn import Vector, atomic, items, kernel, math, struct
from krn import types as T

log = logging.getLogger("705_workloads_gather_scatter_sparse_vectors")
N, ENTRIES = 36, 11


@struct
class SpVec:
    """A sparse vector: the positions of its entries in the dense vector, and their values."""

    indices: Vector[T.u32]
    values: Vector[T.f32]


@kernel
def gather(y: Vector[T.f32], x: SpVec) -> None:
    for k in items(x.values.shape[0]):
        x.values[k] = y[x.indices[k]]


@kernel
def scatter(x: SpVec, y: Vector[T.f32]) -> None:
    for k in items(x.values.shape[0]):
        y[x.indices[k]] = x.values[k]


@kernel
def scale(beta: T.f32, y: Vector[T.f32]) -> None:
    for i in items(y.shape[0]):
        y[i] = beta * y[i]


@kernel
def axpy(alpha: T.f32, x: SpVec, y: Vector[T.f32]) -> None:
    """y += alpha x. The indices of a sparse vector are distinct, so no two threads meet in a cell."""
    for k in items(x.values.shape[0]):
        y[x.indices[k]] = math.fma(alpha, x.values[k], y[x.indices[k]])


@kernel
def spvv(x: SpVec, y: Vector[T.f32], result: Vector[T.f32]) -> None:
    for k in items(x.values.shape[0]):
        atomic.add(result, 0, x.values[k] * y[x.indices[k]])


def check(name: str, got: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4, err_msg=name)
    log.info("%-12s agrees with numpy", name)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(11)  # seed 11, this example's own data
    x = rng.standard_normal(N).astype(np.float32)
    positions = np.sort(rng.choice(N, ENTRIES, replace=False)).astype(np.uint32)

    sparse = SpVec(krn.tensor(positions), krn.tensor(np.zeros(ENTRIES, np.float32)))
    gather[device](x, sparse)
    check("gather", sparse.values.numpy(), x[positions])

    dense = np.zeros(N, np.float32)
    scatter[device](sparse, dense)
    expected = np.zeros(N, np.float32)
    expected[positions] = x[positions]
    check("scatter", dense, expected)

    xs = x.copy()  # scale and axpy update their vector in place, and x is still the reference below
    scale[device](0.5, xs)
    axpy[device](2.0, sparse, xs)
    check("axpy", xs, 0.5 * x + 2.0 * expected)

    result = np.zeros(1, np.float32)
    spvv[device](sparse, xs, result)
    check("spvv", result, np.array([np.dot(x[positions], (0.5 * x + 2.0 * expected)[positions])]))
    log.info("%s gather, scatter, axpy and spvv agree with numpy on %d entries of %d", level, ENTRIES, N)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
