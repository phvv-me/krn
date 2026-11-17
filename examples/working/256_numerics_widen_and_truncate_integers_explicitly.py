"""An explicit conversion widens an unsigned value to u64 without loss and truncates a u32 to its low byte, as Python's
integers do

Inside a kernel `T.u64(x)` widens a u32 value so that a sum of values near 2**32 is exact, where the same sum in u32
wraps. `T.u8(x)` keeps the low eight bits of a u32, so 300 becomes 44, the same as `300 & 0xFF` in Python. Both
conversions are spelled out in the source, since a u32 and a u8 never combine implicitly. The host side checks each lane
against Python's integers on every device the session lists.

Milestone: 2
Topics: explicit integer widening to u64, low-bit truncation by conversion, wrapping sums, Python integers as reference
Needs: 207_numerics_number_protocols_on_the_host_and_in_kernels
"""

import logging

import numpy as np

import krn
from krn import Items, grid, kernel
from krn import types as T

log = logging.getLogger("256_numerics_widen_and_truncate_integers_explicitly")


@kernel
def widened_pair_sum(x: T.vu32, y: T.vu32, out: T.vu64) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = T.u64(x[i]) + T.u64(y[i])


@kernel
def wrapped_pair_sum(x: T.vu32, y: T.vu32, out: T.vu32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] + y[i]


@kernel
def low_byte(x: T.vu32, out: T.vu8) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = T.u8(x[i])


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    big = [2**32 - 1, 2**32 - 2, 3, 2**31]
    x = np.array(big, np.uint32)
    y = np.array([2**32 - 1, 5, 4, 2**31], np.uint32)
    out = krn.zeros(4, dtype=T.u64, device=device)
    widened_pair_sum[device](krn.tensor(x, device=device), krn.tensor(y, device=device), out, launch=Items(4))
    device.sync()
    want = [a + b for a, b in zip(big, y.tolist(), strict=True)]
    assert out.numpy().tolist() == want, (out.numpy().tolist(), want)
    log.info("%s u64(x) + u64(y) keeps every sum exact: %s", level, out.numpy().tolist())

    wrapped = krn.zeros(4, dtype=T.u32, device=device)
    wrapped_pair_sum[device](krn.tensor(x, device=device), krn.tensor(y, device=device), wrapped, launch=Items(4))
    device.sync()
    assert wrapped.numpy().tolist() == [(a + b) % 2**32 for a, b in zip(big, y.tolist(), strict=True)]
    log.info("%s the same sum in u32 wraps: %s", level, wrapped.numpy().tolist())

    values = np.array([300, 255, 256, 2**32 - 1], np.uint32)
    low = krn.zeros(4, dtype=T.u8, device=device)
    low_byte[device](krn.tensor(values, device=device), low, launch=Items(4))
    device.sync()
    assert low.numpy().tolist() == [v & 0xFF for v in values.tolist()], low.numpy().tolist()
    log.info("%s u8(x) keeps the low byte: %s", level, low.numpy().tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
