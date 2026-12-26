"""SAXPY in the SIMT style, and what strict arithmetic asks of the code you write

One thread handles one element, as CUDA programmers write it: `grid.thread_rank()` names the element, and the guard `i <
x.shape[0]` keeps the ragged tail of the launch away from memory. `launch=Items(n)` starts one thread for each element.
Strict arithmetic rounds each product and each sum on its own, so the saxpy result is the NumPy result bit for bit. The
scalar `a` is an unannotated Python number, which adopts the float type it meets. A widened operand is spelled
`T.u32(byte)`: `byte_checksum` widens each byte, and its multiply and add are the plain operators, which wrap, since a
checked multiply that overflows fails its lane. The 1000 items are not a multiple of the block, so the last block is
ragged.

Milestone: 1
Topics: SIMT, strict arithmetic, widening
Needs: 000_baseline_hash_integers_on_a_device
"""

import logging

import numpy as np

import krn
from krn import Items, grid, kernel
from krn import types as T

log = logging.getLogger("100_language_write_saxpy_in_the_simt_style")


@kernel
def saxpy(a: T.f32, x: T.vf32, y: T.vf32, out: T.vf32) -> None:
    """out = a * x + y, rounded twice: strict arithmetic never fuses the multiply and the add on its own."""
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = a * x[i] + y[i]


@kernel
def byte_checksum(data: T.vu8, out: T.vu32) -> None:
    """A position-weighted checksum: `T.u32(...)` widens each byte, and the operators keep it modulo 2**32."""
    i = grid.thread_rank()
    if i < data.shape[0]:
        out[i] = T.u32(data[i]) * 2654435761 + T.u32(i)


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(0)
    n = 1000
    x_host, y_host = rng.random(n, dtype=np.float32), rng.random(n, dtype=np.float32)
    scaled = np.zeros_like(x_host)
    saxpy(2.0, x_host, y_host, scaled, launch=Items(n))
    np.testing.assert_array_equal(scaled, np.float32(2.0) * x_host + y_host)

    data_host = rng.integers(0, 256, n, dtype=np.uint8)
    checksum = np.zeros(n, np.uint32)
    byte_checksum(data_host, checksum, launch=Items(n))
    expected = data_host.astype(np.uint32) * np.uint32(2654435761) + np.arange(n, dtype=np.uint32)
    np.testing.assert_array_equal(checksum, expected)
    log.info("%s saxpy and byte_checksum agree with numpy on %d items", level, n)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
