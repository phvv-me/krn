"""The dropout operation of `krn.rng` on every device `krn.devices()` lists, in its scalar and tile forms.

An element is kept when word 0 of its own Philox block (its counter under the seed) is below the threshold, so the mask
is checked against a Python-integer Philox oracle bit for bit. A kept element is divided by 1 - p in float32, and the
expected value is NumPy's correctly rounded float32 division, so the scaled values must match exactly too. The tile form
runs over a ragged shape, 45 by 70 against 32 by 32 tiles, so the edge lanes are checked as well.
"""

import numpy as np
import pytest

import krn
from krn import Items, Matrix, Vector, block, items, kernel, rng
from krn import types as T

PROBABILITIES = (0.25, 0.5, 0.1)
SEED = 0x9E3779B9


def philox_word0(counter: int, seed: int) -> int:
    """Random123 Philox-4x32-10, word 0, of the counter (counter, 0, 0, 0) under the key (seed, 0), in Python ints."""
    m0, m1, w0, w1 = 0xD2511F53, 0xCD9E8D57, 0x9E3779B9, 0xBB67AE85
    c = [counter, 0, 0, 0]
    k = [seed, 0]
    for _ in range(10):
        p0 = m0 * c[0]
        p1 = m1 * c[2]
        c = [(p1 >> 32) ^ c[1] ^ k[0], p1 & 0xFFFFFFFF, (p0 >> 32) ^ c[3] ^ k[1], p0 & 0xFFFFFFFF]
        k = [(k[0] + w0) & 0xFFFFFFFF, (k[1] + w1) & 0xFFFFFFFF]
    return c[0]


def expected(x: np.ndarray, counter: np.ndarray, p: float) -> np.ndarray:
    keep = np.float32(1 - p)
    words = np.array([philox_word0(int(c), SEED) for c in counter.ravel()], np.uint64).reshape(counter.shape)
    kept = words < rng.keep_threshold(p)
    return np.where(kept, x / keep, np.float32(0.0)).astype(np.float32)


def random_normal_values(rng_host: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Values of magnitude 0.5 to 2 with random signs: normal floats, so no device flushes them to zero."""
    magnitude = rng_host.uniform(0.5, 2.0, shape)
    return (magnitude * rng_host.choice([-1.0, 1.0], shape)).astype(np.float32)


@kernel
def drop_scalars(
    x: Vector[T.f32], counter: Vector[T.u32], seed: T.u32, keep_below: T.u32, keep: T.f32, y: Vector[T.f32]
) -> None:
    for i in items(x.shape[0]):
        y[i] = rng.dropout(x[i], counter[i], seed, keep_below, keep)


@kernel
def drop_tiles(
    x: Matrix[T.f32], index: Matrix[T.u32], seed: T.u32, keep_below: T.u32, keep: T.f32, y: Matrix[T.f32]
) -> None:
    rows, cols = block.tile(32, 32)
    y[rows, cols] = rng.dropout(x[rows, cols], index[rows, cols], seed, keep_below, keep)


@pytest.mark.parametrize("p", PROBABILITIES, ids=lambda p: f"p{p}")
def test_scalar_dropout_matches_the_oracle_mask_and_scale_on_every_device(p: float) -> None:
    n = 4096
    x = random_normal_values(np.random.default_rng(61), (n,))
    counter = np.arange(n, dtype=np.uint32)
    want = expected(x, counter, p)
    for device in krn.devices():
        y = np.zeros(n, np.float32)
        drop_scalars[device](
            x, counter, np.uint32(SEED), np.uint32(rng.keep_threshold(p)), np.float32(1 - p), y, launch=Items(n)
        )
        assert np.array_equal(y, want), (device.target.arch, p, np.flatnonzero(y != want)[:5])


@pytest.mark.parametrize("p", PROBABILITIES, ids=lambda p: f"p{p}")
def test_tile_dropout_over_ragged_edges_matches_the_oracle_on_every_device(p: float) -> None:
    shape = (45, 70)
    x = random_normal_values(np.random.default_rng(67), shape)
    index = np.arange(shape[0] * shape[1], dtype=np.uint32).reshape(shape)
    want = expected(x, index, p)
    for device in krn.devices():
        y = np.zeros(shape, np.float32)
        drop_tiles[device](x, index, np.uint32(SEED), np.uint32(rng.keep_threshold(p)), np.float32(1 - p), y)
        assert np.array_equal(y, want), (device.target.arch, p, np.argwhere(y != want)[:3].tolist())
