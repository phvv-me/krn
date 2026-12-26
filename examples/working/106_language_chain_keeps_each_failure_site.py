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
from krn import Items, grid, host, kernel, testing
from krn import types as T

log = logging.getLogger("106_language_chain_keeps_each_failure_site")


@kernel
def affine_chain(x: T.vf32, a: T.vf32, b: T.vf32, out: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] * a[i] + b[i]


@kernel
def divided_chain(x: T.vi32, y: T.vi32, out: T.vi32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = (x[i] * 2 + 1) // y[i]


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


@testing.on_each_device
def main(device: krn.host.Device) -> None:
    with device:
        rng = np.random.default_rng(11)
        count = 1000
        x = rng.standard_normal(count).astype(np.float32) * 10
        a = rng.standard_normal(count).astype(np.float32)
        b = rng.standard_normal(count).astype(np.float32)
        want = (x * a) + b
        level = f"[device {device.target.arch}]"
        out = krn.zeros(count, dtype=T.f32)
        affine_chain(
            krn.tensor(x),
            krn.tensor(a),
            krn.tensor(b),
            out,
            launch=Items(count),
        )
        device.sync()
        np.testing.assert_array_equal(out.numpy(), want)
        log.info("%s the chain x * a + b matches NumPy float32 bit for bit on %d ragged values", level, count)

        xi = np.array([3, 4, 5, 6], np.int32)
        yi = np.array([1, 0, 2, 3], np.int32)
        out = krn.zeros(4, dtype=T.i32)
        name = Path(__file__).name
        error = delivered(
            device,
            ZeroDivisionError,
            partial(
                divided_chain,
                krn.tensor(xi),
                krn.tensor(yi),
                out,
                launch=Items(4),
            ),
        )
        line = line_of("(x[i] * 2 + 1) // y[i]")
        assert any(f"{name}:{line}:" in note for note in error.__notes__), error.__notes__
        assert "block 0, thread 1" in error.__notes__, error.__notes__
        np.testing.assert_array_equal(out.numpy()[[0, 2, 3]], np.array([7 // 1, 11 // 2, 13 // 3], np.int32))
        log.info("%s the division on line %d names its own step; lanes 0, 2 and 3 kept their results", level, line)


if __name__ == "__main__":
    main()
