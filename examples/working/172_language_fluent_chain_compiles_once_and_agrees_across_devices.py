"""
A fluent chain compiles once for new arrays and again for a changed literal, and it gives the same bits on every device

The same ten-step chain is launched on three new arrays and its cache key stays put, so one program serves them all.
A literal changed from 0.5 to 0.25 gives the right values, and a runtime scalar parameter takes several values.
The chain uses only the IEEE operations of add, multiply, divide and square root, so each device gives the bits of a
NumPy float32 evaluation in the same order, on a ragged matrix of 819 values. Not shown: the number of compiles itself
(the explanation exposes the cache key, not a counter), the emulator and CUDA lanes, which are not devices here, and the
multiply-then-add rounding inside the chain, which example 247 shows at the scalar level.

Milestone: 7
Topics: fluent chains, program cache, literals as code, scalar parameters, bit parity across devices
Needs: 130_language_chain_a_fluent_expression
"""

import logging

import numpy as np

import krn
from krn import block, kernel
from krn import types as T

log = logging.getLogger("172_language_fluent_chain_compiles_once_and_agrees_across_devices")


@kernel
def ten_steps(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    v = x[rows, cols]
    out[rows, cols] = (((((v * 1.5 + 0.25) * v - 2.0) / 3.0 + v) * v).abs().sqrt() + v) * 0.5 - v


@kernel
def scaled_by_literal(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols] * 0.5


@kernel
def scaled_by_quarter(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols] * 0.25


@kernel
def scaled_by_parameter(x: T.mf32, s: T.f32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols] * s


def reference(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32)
    step = (((v * np.float32(1.5) + np.float32(0.25)) * v - np.float32(2.0)) / np.float32(3.0) + v) * v
    return (np.sqrt(np.abs(step)) + v) * np.float32(0.5) - v


def main() -> None:
    rng = np.random.default_rng(172)
    ragged = rng.uniform(-4.0, 4.0, (63, 13)).astype(np.float32)
    keys = []
    for _ in range(3):
        batch = rng.uniform(-4.0, 4.0, (63, 13)).astype(np.float32)
        keys.append(ten_steps.explain(batch, np.zeros_like(batch)).cache)
    assert len(set(keys)) == 1, keys
    log.info("[inspect] three new arrays share one cache key: %s", keys[0])

    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            source = krn.tensor(ragged)
            out = krn.tensor(np.zeros((63, 13), np.float32))
            ten_steps(source, out)
            np.testing.assert_array_equal(out.numpy(), reference(ragged))
            log.info(
                "%s the ten-step chain on 819 ragged values equals the NumPy float32 evaluation bit for bit", level
            )

            for kernel_fn, factor in ((scaled_by_literal, 0.5), (scaled_by_quarter, 0.25)):
                scaled = krn.tensor(np.zeros((63, 13), np.float32))
                kernel_fn(source, scaled)
                np.testing.assert_array_equal(scaled.numpy(), (ragged * np.float32(factor)))
            for factor in (0.5, 0.25):
                scaled = krn.tensor(np.zeros((63, 13), np.float32))
                scaled_by_parameter(source, np.float32(factor), scaled)
                np.testing.assert_array_equal(scaled.numpy(), ragged * np.float32(factor))
            log.info("%s a literal 0.5, a literal 0.25 and a runtime scalar each give their own values", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
