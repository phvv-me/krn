"""Combine two tensors elementwise with `ein`: `op="subtract"` or `op="multiply"` aligns every axis by name, so an
operand stored in another axis order is permuted as a view. Each input must carry every output axis: a broadcast (an
axis one input lacks) is refused by name, with the way out.

Milestone: 1
Topics: index strings, elementwise, transposed operands, named refusals
Needs: 185_language_reduce_tile_rows_with_ein
"""

import logging

import numpy as np

import krn
from krn.errors import EinError

log = logging.getLogger("187_language_combine_tensors_elementwise_with_ein")


def main() -> None:
    rng = np.random.default_rng(187)
    a = rng.uniform(-2.0, 2.0, (4, 6)).astype(np.float32)
    b = rng.uniform(-2.0, 2.0, (4, 6)).astype(np.float32)
    stored = np.ascontiguousarray(b.T)  # (6, 4): stored[n, m] is b[m, n]
    for device in krn.devices():
        x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
        difference = krn.ein("m n, m n -> m n", x, y, op="subtract").numpy()
        product = krn.ein("m n, n m -> m n", x, krn.tensor(stored, device=device), op="multiply").numpy()
        np.testing.assert_allclose(difference, a - b, rtol=1e-6, atol=1e-6, err_msg=str(device))
        np.testing.assert_allclose(product, a * b, rtol=1e-6, atol=1e-6, err_msg=str(device))
        log.info("[device %s] subtract and multiply match numpy, the transposed operand by view", device.target.arch)
        try:
            krn.ein("m n, n -> m n", x, krn.tensor(a[0], device=device), op="multiply")
        except EinError as error:
            reason = str(error).split(": ", 1)[-1][:80]
            log.info("[device %s] a broadcast is refused by name: %s", device.target.arch, reason)
        else:
            raise AssertionError(f"{device.target.arch}: a broadcast was not refused")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
