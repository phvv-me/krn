"""Fluent chains: one expression per element, and `explain` names each step

`x[rows, cols].exp().clip(2.8, 3.8)` is sugar for nested calls of `krn.math`, so a chain becomes one expression per
element and one loop body. A named value (`t = ...`) and a reduction (`.sum(...)`) end the elementwise region. The input
is 5 by 250 float32 from a seeded normal with scale 3, so its 1250 values are not a multiple of the block, and the
second block of rows is partial. The clip bounds 2.8 and 3.8 hold part of the values, so both clips change results.

Milestone: 1
Topics: fluent chains, explain, regions
Needs: 120_language_mutate_arrays_and_tiles_with_stores
"""

import logging

import numpy as np

import krn
from krn import Tile, block, kernel
from krn import types as T
from krn.math import where

log = logging.getLogger("130_language_chain_a_fluent_expression")


@kernel
def leaky(v: Tile[T.f32, T.L[2]]) -> Tile[T.f32, T.L[2]]:
    return where(v > 0.0, v * 0.5, v * 0.01)


@kernel
def one_chain(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = (leaky(x[rows, cols]) * 0.5 + 1.0).exp().clip(2.8, 3.8).sqrt() * 2.0 + 0.25


@kernel
def named_then_reduced(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    t = leaky(x[rows, cols]).exp()
    out[rows, cols] = t * t.sum(axis=1, keepdims=True)


def leaky_reference(v: np.ndarray) -> np.ndarray:
    return np.where(v > 0.0, v * 0.5, v * 0.01)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    source = (np.random.default_rng(13).standard_normal((5, 250)) * 3).astype(np.float32)
    exact = leaky_reference(source.astype(np.float64))
    out = np.zeros((5, 250), np.float32)

    one_chain(source, out)
    np.testing.assert_allclose(out, np.sqrt(np.clip(np.exp(exact * 0.5 + 1.0), 2.8, 3.8)) * 2.0 + 0.25, rtol=1e-5)
    log.info("%s one_chain matches the float64 reference within rtol 1e-5", level)
    for name, value, why in one_chain.explain(source, out).steps:
        log.info("[inspect] %s: %s; %s", name, value, why)

    named_then_reduced(source, out)
    np.testing.assert_allclose(out, np.exp(exact) * np.exp(exact).sum(axis=1, keepdims=True), rtol=1e-4)
    log.info("%s named_then_reduced matches the float64 reference within rtol 1e-4", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
