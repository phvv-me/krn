"""Fluent chains: one expression per element, `explain` names each step and region, and a temporary is refused

`x[rows, cols].map(leaky).mul(0.5)...` is sugar for nested calls, so the ten steps of `ten_steps` become one
expression per element and one loop body. A named step (`t = ...`) and a reduction (`.sum(...)`) end the elementwise
region, and `explain` lists where and why. `squash_in_place` uses the trailing-underscore twins, which store back into
`x`. A chain that cannot be written this way is refused at its step: `exp_` needs a variable or a slice to store into,
so `(x + 1).exp_()` is refused at capture, before any device work, and the message names the plain `exp` that does the
same computation. The input is 5 by 250 float32 from a seeded normal with scale 3, so its 1250 values are not a
multiple of the block, and the second block of rows is partial. The clip bounds 2.8 and 3.8 hold part of the values,
so both clips change results.

Milestone: 1
Topics: fluent chains, in-place twins, explain, regions, refusals
Needs: 120_language_mutate_arrays_and_tiles_with_stores
"""

import logging
from pathlib import Path

import numpy as np

import krn
from krn import Tile, block, kernel
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError
from krn.math import where

log = logging.getLogger("130_language_chain_a_fluent_expression")
THIS = Path(__file__).resolve()


@kernel
def leaky(v: Tile[T.f32, T.L[2]]) -> Tile[T.f32, T.L[2]]:
    return where(v > 0.0, v * 0.5, v * 0.01)


@kernel
def ten_steps(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = (
        x[rows, cols]
        .map(leaky)
        .mul(0.5)
        .add(1.0)
        .exp()
        .where(lambda v: v < 4.0, 4.0)
        .clip(2.8, 3.8)
        .sqrt()
        .mul(2.0)
        .add(0.25)
        .clip(-6.0, 4.0)
    )


@kernel
def named_then_reduced(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    t = x[rows, cols].map(leaky).exp()
    out[rows, cols] = t.mul(t.sum(axis=1, keepdims=True))


@kernel
def squash_in_place(x: T.mf32) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    x[rows, cols].map_(lambda v: v * 0.5).exp_().clip_(-6.0, 6.0)


@kernel
def temporary_receiver(x: T.mf32) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    (x[rows, cols] + 1.0).exp_()


@kernel
def plain_form(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = (x[rows, cols] + 1.0).exp()


def leaky_reference(v: np.ndarray) -> np.ndarray:
    return np.where(v > 0.0, v * 0.5, v * 0.01)


def ten_steps_reference(v: np.ndarray) -> np.ndarray:
    v = np.exp(leaky_reference(v) * 0.5 + 1.0)
    v = np.clip(np.where(v < 4.0, v, 4.0), 2.8, 3.8)
    return np.clip(np.sqrt(v) * 2.0 + 0.25, -6.0, 4.0)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(13)
    source = (rng.standard_normal((5, 250)) * 3).astype(np.float32)
    log.info("%s x[0, :4]=%s", level, source[0, :4].tolist())
    out = np.zeros((5, 250), np.float32)

    ten_steps[device](source, out)
    np.testing.assert_allclose(out, ten_steps_reference(source.astype(np.float64)), rtol=1e-5)
    log.info("%s ten_steps matches the float64 reference within rtol 1e-5", level)

    report = ten_steps[device].explain(source, out)
    for name, value, why in report.steps:
        log.info("[inspect] %s: %s; %s", name, value, why)
    assert len(report.steps) == 10
    assert not any(name.startswith("region ") for name, _, _ in report.regions)
    log.info("[inspect] regions: none, one expression per element")

    named_then_reduced[device](source, out)
    t = np.exp(leaky_reference(source.astype(np.float64)))
    np.testing.assert_allclose(out, t * t.sum(axis=1, keepdims=True), rtol=1e-4)
    log.info("%s named_then_reduced matches the float64 reference within rtol 1e-4", level)

    report = named_then_reduced[device].explain(source, out)
    for name, value, why in report.regions:
        log.info("[inspect] %s: %s; %s", name, value, why)
    assert [name for name, _, _ in report.regions] == ["region 1", "region 2"]

    try:
        capture(temporary_receiver, target=device.target)
    except CaptureError as error:
        first = str(error).splitlines()[0].replace(f"{THIS.parent}/", "")
        assert "`exp_` updates a tile variable or a tensor slice in place" in first
        assert "use `exp`" in first
        log.info("[capture] refused before any device work: %s", first)
    else:
        raise AssertionError("expected CaptureError: a temporary receiver has no storage to update")

    plain_form[device](source, out)
    np.testing.assert_allclose(out, np.exp(source.astype(np.float64) + 1.0), rtol=1e-5)
    log.info("%s the plain form, exp of (x + 1), agrees with numpy on %d x %d", level, *source.shape)

    stored = source.copy()
    squash_in_place[device](stored)
    np.testing.assert_allclose(stored, np.clip(np.exp(source.astype(np.float64) * 0.5), -6.0, 6.0), rtol=1e-5)
    log.info("%s squash_in_place stored back into x", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
