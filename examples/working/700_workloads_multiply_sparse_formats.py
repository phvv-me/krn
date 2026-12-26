"""Sparse matrices in five layouts multiplied by a vector and by a matrix with `@`

A sparse matrix is a struct of dense vectors, and the class of the operand picks the layout at launch: `csr`, `ell`,
`coo` and `bsr` pack a NumPy array and measure its rows while they do. `matrix @ x` then takes the kernel that was
fastest for such rows on the card, and `krn.trace()` names it. Every result is checked against NumPy with a tolerance
of 1e-4 for float32 sums of at most 36 terms of unit-normal values.

Milestone: 10
Topics: sparse formats, SpMV, SpMM, routes, trace
Needs: 425_threads_exchange_values_between_warp_lanes
"""

import logging

import numpy as np

import krn
from krn.la.sparse import bsr, coo, csr, ell

log = logging.getLogger("700_workloads_multiply_sparse_formats")


def random_dense(rng: np.random.Generator, rows: int, columns: int, density: float) -> np.ndarray:
    """A random sparse matrix as a dense one; some rows are empty and one is full."""
    matrix = rng.standard_normal((rows, columns)).astype(np.float32)
    matrix *= rng.random((rows, columns)) < density
    matrix[rng.integers(0, rows)] = 0.0
    matrix[rng.integers(0, rows), :] = rng.standard_normal(columns).astype(np.float32)
    return matrix


def main() -> None:
    device = krn.device()
    rng = np.random.default_rng(5)
    rows, columns, width = 40, 36, 9
    dense = random_dense(rng, rows, columns, 0.15)
    x = rng.standard_normal(columns).astype(np.float32)
    b = rng.standard_normal((columns, width)).astype(np.float32)
    layouts = {
        "csr": csr(device, dense),
        "ell": ell(device, dense),
        "coo": coo(device, dense),
        "bsr2": bsr(device, dense, 2),
        "bsr4": bsr(device, dense, 4),
    }
    for name, matrix in layouts.items():
        y = matrix @ krn.tensor(x, device=device)
        with krn.trace() as run:
            c = matrix @ krn.tensor(b, device=device)
        np.testing.assert_allclose(y.numpy(), dense @ x, rtol=1e-4, atol=1e-4, err_msg=name)
        np.testing.assert_allclose(c.numpy(), dense @ b, rtol=1e-4, atol=1e-4, err_msg=name)
        chosen = run.decision("spmm").implementation
        log.info("[device %s] %s agrees with numpy, %d columns by %s", device.target.arch, name, width, chosen)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
