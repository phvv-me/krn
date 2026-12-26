"""Hash integers on a device: a NumPy array goes in, a device tensor comes out, and the kernel names no output argument.

The hash multiplies by an odd constant and folds the high bits down. The multiply is the plain `*`, which wraps modulo
2**32 as integer arithmetic does. `out = empty_like(x)` names the array that the launch fills, and
`return out` returns it, so `hash_u32(integers)` copies the NumPy input to the device and returns a device tensor, whose
`.numpy()` reads it back. A call whose arguments are all device tensors runs where they live and returns its array once
the launch has finished. The size is not a multiple of the block, so the last block is ragged, and each result must
agree bit for bit with NumPy.

Milestone: 0
Topics: devices, launch, numpy copies, returned arrays
Needs: none
"""

import logging

import numpy as np

import krn
from krn import T, empty_like, items, kernel

log = logging.getLogger("000_baseline_hash_integers_on_a_device")
SIZE = 1_000_003


@kernel
def hash_u32(x: T.vu32) -> T.vu32:
    out = empty_like(x)
    for i in items(x):
        out[i] = ((x[i] * 40503) >> 4) ^ x[i]
    return out


def expected(x: np.ndarray) -> np.ndarray:
    return ((x * np.uint32(40503)) >> np.uint32(4)) ^ x


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    integers = np.arange(SIZE, dtype=np.uint32) * np.uint32(0x9E3779B9)

    hashed = hash_u32(integers)
    np.testing.assert_array_equal(hashed.numpy(), expected(integers))
    log.info("%s numpy in, device tensor out: %d integers match numpy", level, SIZE)

    on_device = krn.tensor(integers, device=krn.device())
    again = hash_u32(on_device)
    np.testing.assert_array_equal(again.numpy(), expected(integers))
    log.info("%s device in, device out: %d integers match numpy", level, SIZE)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
