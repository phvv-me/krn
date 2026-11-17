"""Name the axes: `x.ein` reads an index string, so a view, a reduction and a matrix product are one notation

`Tensor.ein` takes a string that names every axis. Bracketed axes are the ones an `op` reduces, unbracketed axes stay in
the output, a group `(a b)` in the output flattens two axes, and two inputs that share one axis contract it. A
permutation is a view, so `b h w c -> b c h w` moves no bytes. A refusal names the form to write instead, so a diagonal
such as `a a -> a` is refused with its reason.

Milestone: 1
Topics: index strings, views, reductions, matrix products, named refusals
Needs: none
"""

import logging

import numpy as np

import krn
from krn.errors import EinError

log = logging.getLogger("198_language_name_axes_with_ein")


def main() -> None:
    rng = np.random.default_rng(198)
    x = rng.standard_normal((2, 3, 4, 5)).astype(np.float32)  # b h w c
    left = rng.standard_normal((4, 6)).astype(np.float32)  # k m
    right = rng.standard_normal((4, 5)).astype(np.float32)  # k n
    rows = rng.standard_normal((8, 15)).astype(np.float32)

    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        np.testing.assert_array_equal(
            krn.tensor(x, device=device).ein("b h w c -> b c h w").numpy(), x.transpose(0, 3, 1, 2), err_msg=level
        )
        np.testing.assert_allclose(
            krn.tensor(rows, device=device).ein("a [b] -> a 1", op="sum").numpy(),
            rows.sum(axis=1, keepdims=True, dtype=np.float64),
            rtol=1e-5,
            err_msg=level,
        )
        np.testing.assert_allclose(
            krn.tensor(x, device=device).ein("b h [w c] -> b h", op="mean").numpy(),
            x.mean(axis=(2, 3), dtype=np.float64),
            rtol=1e-5,
            err_msg=level,
        )
        np.testing.assert_allclose(
            krn.tensor(left, device=device).ein("k m, k n -> m n", krn.tensor(right, device=device)).numpy(),
            left.T.astype(np.float64) @ right.astype(np.float64),
            rtol=1e-5,
            atol=1e-5,
            err_msg=level,
        )
        log.info("%s a view, a kept-axis sum, a mean over trailing axes and a transposed product match numpy", level)

    try:
        device = next(iter(krn.devices()))
        krn.tensor(rows, device=device).ein("a a -> a")
    except EinError as error:
        log.info("refused by name: %s", error)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
