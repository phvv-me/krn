"""A fluent chain rounds each step as NumPy does on every device, and a checked step inside the chain names its own line
when it fails

A chain of float32 steps `x * a + b`, evaluated in the order it is written, gives the bits of NumPy's float32 evaluation
of the same steps: the multiply rounds, then the add rounds, on every device. An integer chain with a division in its
middle fails in one lane when the divisor is zero, and the error's note names the line of the division, not the line of
the chain, so a long chain still points at the step that failed. The other lanes keep their results.

Milestone: 1
Topics: fluent chains, step rounding, bit parity across devices, checked step inside a chain, failure site
Needs: 172_language_fluent_chain_compiles_once_and_agrees_across_devices
"""

import logging
from functools import partial
from pathlib import Path

import numpy as np

import krn
from krn import Items, Vector, grid, host, kernel
from krn import types as T

log = logging.getLogger("106_language_chain_keeps_each_failure_site")


@kernel
def affine_chain(x: Vector[T.f32], a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] * a[i] + b[i]


@kernel
def divided_chain(x: Vector[T.i32], y: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = (x[i] * 2 + 1) // y[i]  # the division is the step that can fail


def line_of(marker: str) -> int:
    """The 1-based line of this file that holds `marker`."""
    return next(n for n, text in enumerate(Path(__file__).read_text().splitlines(), 1) if marker in text)


def delivered(device: host.Device, error_class: type[BaseException], launch: partial) -> BaseException:
    """Runs one launch that must deliver `error_class` at sync, and returns that exception."""
    try:
        launch()
        device.sync()
    except error_class as error:
        return error
    raise AssertionError(f"no {error_class.__name__} was delivered")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    rng = np.random.default_rng(11)
    count = 1000  # ragged: not a multiple of the lane width
    x = rng.standard_normal(count).astype(np.float32) * 10
    a = rng.standard_normal(count).astype(np.float32)
    b = rng.standard_normal(count).astype(np.float32)
    want = (x * a) + b  # NumPy float32: the product rounds, then the sum rounds
    level = f"[device {device.target.arch}]"
    out = krn.zeros(count, dtype=T.f32, device=device)
    affine_chain[device](
        krn.tensor(x, device=device),
        krn.tensor(a, device=device),
        krn.tensor(b, device=device),
        out,
        launch=Items(count),
    )
    device.sync()
    np.testing.assert_array_equal(out.numpy(), want)
    log.info("%s the chain x * a + b matches NumPy float32 bit for bit on %d ragged values", level, count)

    xi = np.array([3, 4, 5, 6], np.int32)
    yi = np.array([1, 0, 2, 3], np.int32)  # lane 1 divides by zero
    out = krn.zeros(4, dtype=T.i32, device=device)
    name = Path(__file__).name
    error = delivered(
        device,
        ZeroDivisionError,
        partial(
            divided_chain[device],
            krn.tensor(xi, device=device),
            krn.tensor(yi, device=device),
            out,
            launch=Items(4),
        ),
    )
    line = line_of("the division is the step that can fail")
    assert any(f"{name}:{line}:" in note for note in error.__notes__), error.__notes__
    assert "block 0, thread 1" in error.__notes__, error.__notes__
    np.testing.assert_array_equal(out.numpy()[[0, 2, 3]], np.array([7 // 1, 11 // 2, 13 // 3], np.int32))
    log.info("%s the division on line %d names its own step; lanes 0, 2 and 3 kept their results", level, line)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
