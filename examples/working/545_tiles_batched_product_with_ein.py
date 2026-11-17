"""Batch a product with `ein`: `krn.ein("b m k, b k n -> b m n", x, y)` multiplies each pair of matrices in one
launch. The batch is the z axis of the grid, so every block along it reads its batch index, and blocks along x and y
tile each product. The batch must lead both inputs and the output, and a batch in another position is refused by name.

Milestone: 1
Topics: index strings, batched products, grid axes, tiles, named refusals
Needs: 540_tiles_einsum_beside_matmul_in_a_k_loop
"""

import logging

import numpy as np

import krn
from krn.errors import EinError

log = logging.getLogger("545_tiles_batched_product_with_ein")


def main() -> None:
    rng = np.random.default_rng(545)
    x = rng.standard_normal((3, 20, 24)).astype(np.float32)
    y = rng.standard_normal((3, 24, 17)).astype(np.float32)
    want = np.einsum("bmk,bkn->bmn", x.astype(np.float64), y.astype(np.float64))
    for device in krn.devices():
        out = krn.ein("b m k, b k n -> b m n", krn.tensor(x, device=device), krn.tensor(y, device=device)).numpy()
        np.testing.assert_allclose(out, want, rtol=1e-4, atol=1e-4, err_msg=str(device))
        log.info("[device %s] three batched products of ragged tiles match numpy einsum", device.target.arch)
        try:
            krn.ein(
                "m b k, b k n -> b m n",
                krn.tensor(np.ascontiguousarray(x.transpose(1, 0, 2)), device=device),
                krn.tensor(y, device=device),
            )
        except EinError as error:
            reason = str(error).split(": ", 1)[-1][:80]
            log.info("[device %s] a batch in another position is refused by name: %s", device.target.arch, reason)
        else:
            raise AssertionError(f"{device.target.arch}: a batch in another position was not refused")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
