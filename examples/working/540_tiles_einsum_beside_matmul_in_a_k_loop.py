"""Tile.ein in a kernel: the tiled GEMM's K loop written with `ein` beside the `@` form

`a[rows, ks].ein("m k, k n -> m n", b[ks, cols])` is the tile product `a[rows, ks] @ b[ks, cols]`, read from an index
string at capture. An operand stored in the other order, here `a` held transposed as (k, m), is transposed inside the
kernel with `ein("k m, k n -> m n", ...)`. The three K loops compute one blocked product, and the example checks each
against NumPy and each against the others.

Milestone: 1
Topics: tiles, index strings, matrix products, K loops, transposed operands
Needs: 610_dense_write_one_gemm_as_a_template
"""

import logging

import numpy as np

import krn
from krn import block, kernel, pipelined, zeros
from krn import types as T

log = logging.getLogger("540_tiles_einsum_beside_matmul_in_a_k_loop")


@kernel
def gemm_matmul(a: T.mf32, b: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(16, 16)
    acc = zeros(T.f32, 16, 16)
    for ks in pipelined(a.shape[1], 16):
        acc += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = acc


@kernel
def gemm_ein(a: T.mf32, b: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(16, 16)
    acc = zeros(T.f32, 16, 16)
    for ks in pipelined(a.shape[1], 16):
        acc += a[rows, ks].ein("m k, k n -> m n", b[ks, cols])
    out[rows, cols] = acc


@kernel
def gemm_ein_transposed(a_t: T.mf32, b: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(16, 16)
    acc = zeros(T.f32, 16, 16)
    for ks in pipelined(a_t.shape[0], 16):
        acc += a_t[ks, rows].ein("k m, k n -> m n", b[ks, cols])
    out[rows, cols] = acc


def main() -> None:
    rng = np.random.default_rng(540)
    a = rng.standard_normal((32, 48)).astype(np.float32)
    b = rng.standard_normal((48, 32)).astype(np.float32)
    a_t = np.ascontiguousarray(a.T)
    want = np.einsum("mk,kn->mn", a.astype(np.float64), b.astype(np.float64))
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            matmul = krn.empty((32, 32), dtype=T.f32)
            gemm_matmul(krn.tensor(a), krn.tensor(b), matmul)
            ein = krn.empty((32, 32), dtype=T.f32)
            gemm_ein(krn.tensor(a), krn.tensor(b), ein)
            transposed = krn.empty((32, 32), dtype=T.f32)
            gemm_ein_transposed(krn.tensor(a_t), krn.tensor(b), transposed)
            for label, out in (("@", matmul), ("ein", ein), ("ein with a transposed operand", transposed)):
                np.testing.assert_allclose(out.numpy(), want, rtol=1e-4, atol=1e-4, err_msg=f"{label} on {device}")
            np.testing.assert_allclose(ein.numpy(), matmul.numpy(), rtol=1e-6, atol=1e-5, err_msg=str(device))
            np.testing.assert_allclose(transposed.numpy(), matmul.numpy(), rtol=1e-5, atol=1e-5, err_msg=str(device))
            log.info("%s the K loop with ein matches numpy and the @ form, and so does the transposed operand", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
