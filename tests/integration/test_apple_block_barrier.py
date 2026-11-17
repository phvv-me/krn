"""The block barrier on every Apple device `krn.devices()` lists: each thread of a block takes its neighbor's value
through shared memory, with two barriers a round, for 200 rounds. Each round moves every value one slot, so a thread
that reads before its neighbor has written, or writes before its neighbor has read, leaves a wrong value. The result
must equal NumPy's rotation of every block exactly."""

import numpy as np
import pytest

import krn
from krn import Blocks, Const, Vector, block, grid, kernel, shared_array, thread
from krn import types as T
from krn.facts.targets import Apple

THREADS = 256
ROUNDS = 200


@kernel
def rotate_through_barriers(x: Vector[T.u32], out: Vector[T.u32], rounds: Const[int]) -> None:
    scratch = shared_array(T.u32, 256)
    t = thread.index().x
    scratch[t] = x[grid.thread_rank()]
    block.sync()
    for _ in range(rounds):
        neighbor = scratch[(t + 1) % 256]
        block.sync()
        scratch[t] = neighbor
        block.sync()
    out[grid.thread_rank()] = scratch[t]


def test_a_neighbor_exchange_through_block_barriers_is_exact_over_200_rounds_on_every_apple_device() -> None:
    blocks = 3
    x = np.random.default_rng(7).permutation(blocks * THREADS).astype(np.uint32)
    want = np.roll(x.reshape(blocks, THREADS), -ROUNDS, axis=1).reshape(-1)
    apple = [device for device in krn.devices() if isinstance(device.target, Apple)]
    if not apple:
        pytest.skip("no Apple device is listed")
    for device in apple:
        out = np.zeros_like(x)
        rotate_through_barriers[device](x, out, ROUNDS, launch=Blocks(blocks, threads=THREADS))
        np.testing.assert_array_equal(out, want, err_msg=f"block barrier on {device.target.arch}")
