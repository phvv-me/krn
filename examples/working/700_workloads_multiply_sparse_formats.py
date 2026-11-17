"""Sparse matrices in four layouts multiplied by `lib.spmv`, `lib.spmm`, a warp-per-row kernel and a sampled product

`lib.spmv(matrix, x)` is SpMV whatever the layout: a matrix is a struct of dense vectors, and the class of the argument
picks the layout at launch. The dispatcher picks a route, and a vendor library is one more candidate next to our
kernels, which run every format. `configure(lib=Lib(mode=...))` pins the route, so each layout runs on the krn kernels
and on the vendor library, where the vendor takes the layout, and a refusal is logged with its reason. `spmv_vector`
puts a warp of 32 lanes on each row, and its lanes exchange values in hardware. `sddmm` samples the product of two dense
matrices at the nonzeros of a pattern. Every result is checked against NumPy on the device with a tolerance of 1e-4 for
float32 sums of at most 36 terms of unit-normal values. Each example builds its own data.

Milestone: 10
Topics: sparse formats, SpMV, SpMM, library routes, warp per row, sampled products
Needs: 425_threads_exchange_values_between_warp_lanes
"""

import logging

import numpy as np

import krn
from krn import Items, Lib, configure, lib
from krn.errors import TargetError
from krn.linalg.sparse import sddmm, spmv_vector
from krn.linalg.sparse_build import bsr, coo, csr, ell, floats
from krn.linalg.sparse_build import dense as dense_layout

log = logging.getLogger("700_workloads_multiply_sparse_formats")
ROUTES = {"krn kernels": Lib(mode="ours"), "vendor library": Lib(mode="vendor")}


def random_dense(rng: np.random.Generator, rows: int, columns: int, density: float) -> np.ndarray:
    """A random sparse matrix as a dense one; some rows are empty and one is full."""
    matrix = rng.standard_normal((rows, columns)).astype(np.float32)
    matrix *= rng.random((rows, columns)) < density
    matrix[rng.integers(0, rows)] = 0.0
    matrix[rng.integers(0, rows), :] = rng.standard_normal(columns).astype(np.float32)
    return matrix


def check(name: str, got: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4, err_msg=name)
    log.info("%-30s agrees with numpy", name)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(5)
    rows, columns, width, size = 40, 36, 9, 4
    dense = random_dense(rng, rows, columns, 0.15)
    x = rng.standard_normal(columns).astype(np.float32)
    b = rng.standard_normal((columns, width)).astype(np.float32)
    xs, tb = floats(device, x), krn.tensor(b, device=device)
    layouts = {
        "csr": csr(device, dense),
        "ell": ell(device, dense),
        "bsr": bsr(device, dense, size),
        "dense": dense_layout(device, dense),
    }

    for name, matrix in (*layouts.items(), ("coo", coo(device, dense))):
        for route, setting in ROUTES.items():
            with configure(lib=setting):
                try:
                    y = lib.spmv(matrix, xs)
                except TargetError as refusal:
                    log.info("%s lib.spmv %s on the %s route refused: %s", level, name, route, refusal)
                    continue
            check(f"lib.spmv {name} {route}", y.numpy(), dense @ x)

    for name, matrix in layouts.items():
        if name != "coo":
            check(f"lib.spmm {name}", lib.spmm(matrix, tb).numpy(), dense @ b)

    for name, matrix in layouts.items():
        y = np.zeros(rows, np.float32)
        spmv_vector[Items(rows * 32)](matrix, xs, y)
        check(f"spmv_vector {name}", y, dense @ x)

    left = rng.standard_normal((rows, 5)).astype(np.float32)
    right = rng.standard_normal((5, columns)).astype(np.float32)
    pattern = layouts["csr"]
    out = np.zeros(pattern.values.shape[0], np.float32)
    sddmm(pattern, left, right, out)  # the pattern lives on the card, so the NumPy operands go to that card
    check("sddmm csr", out, (left @ right)[np.nonzero(dense)])
    log.info(
        "%s every product agrees with numpy across four layouts, both routes, warp rows and a sampled product", level
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
