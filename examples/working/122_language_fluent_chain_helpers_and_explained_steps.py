"""
Helpers in a fluent chain inline into one element loop, and the explanation lists each step and its boundary

Ten helper calls in one chain inline into a single elementwise kernel with no region boundary, and a helper that uses
its argument twice (the sigmoid form) gives the values NumPy gives. The explanation lists one row per step with its
source span, and a reduction in the middle of a chain prints a region boundary with its reason. Not shown: the count of
generated buffers and loops in the device text, which the explanation does not print, and the per-element local the item
names, which is an internal form.

Milestone: 1
Topics: helper inlining, fluent chains, one element loop, explain steps, region boundaries
Needs: 130_language_chain_a_fluent_expression
"""

import logging

import numpy as np

import krn
from krn import T, block, kernel

log = logging.getLogger("122_language_fluent_chain_helpers_and_explained_steps")


def step(v):
    return v * 1.25 + 0.5


def sigmoid(v):
    return 1.0 / (1.0 + (-v * v).exp() + v * 0.0)


@kernel
def ten_helpers(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = step(step(step(step(step(step(step(step(step(step(x[rows, cols])))))))))) - 1.0


@kernel
def sigmoid_chain(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = sigmoid(x[rows, cols])


@kernel
def boundary_chain(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    values = x[rows, cols]
    out[rows, cols] = values * 2.0 - values.sum(axis=1, keepdims=True)


def main() -> None:
    x = np.linspace(-2.0, 2.0, 4 * 16, dtype=np.float32).reshape(4, 16)
    expected = x.copy()
    for _ in range(10):
        expected = expected * np.float32(1.25) + np.float32(0.5)
    expected = expected - np.float32(1.0)
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            out = krn.tensor(np.zeros((4, 16), np.float32))
            ten_helpers(krn.tensor(x), out)
            np.testing.assert_allclose(out.numpy(), expected, rtol=2**-20)
            log.info("%s ten inlined helpers give the chain's values", level)

            regions = ten_helpers.explain(x, np.zeros_like(x)).regions
            assert len(regions) == 1 and regions[0][1] == "none" and "one elementwise region" in regions[0][2], regions
            log.info("%s the explanation names one elementwise region with no buffer: %s", level, regions[0][2])

            sigmoid_out = krn.tensor(np.zeros((4, 16), np.float32))
            sigmoid_chain(krn.tensor(x), sigmoid_out)
            np.testing.assert_allclose(
                sigmoid_out.numpy(), 1.0 / (1.0 + np.exp(-(x.astype(np.float64) ** 2))), rtol=2**-20
            )
            log.info("%s a helper that uses its argument twice gives the sigmoid form", level)

            explained = boundary_chain.explain(x, np.zeros_like(x))
            boundary = [row for row in explained.steps if "region boundary" in str(row[2])]
            assert boundary, explained.steps
            log.info("%s the reduction prints its boundary reason: %s", level, boundary[0][2])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
