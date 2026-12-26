import numpy as np

import krn
import krn.rng as rng
from krn import Vector, items, kernel
from krn import types as T
from krn.rng import normal, uniform


@kernel
def indexed_uniform(out: Vector[T.f32], seed: T.u64) -> None:
    for i in items(out):
        out[i] = rng.uniform_at(i, seed)


def test_integer_seeds_and_kernel_default_stream_replay_the_same_samples() -> None:
    seed = np.uint64((1 << 64) - 1)
    key = rng.PhiloxKey(seed=int(seed))
    for device in krn.devices():
        draws = rng.uniform(seed, np.int64(8), device=device)
        out = krn.empty(8, dtype=T.f32, device=device)
        indexed_uniform(out, int(seed))
        np.testing.assert_array_equal(draws.numpy(), out.numpy())
        np.testing.assert_array_equal(draws.numpy(), uniform(key, 8, device=device).numpy())
        np.testing.assert_array_equal(rng.normal(seed, 8, device=device).numpy(), normal(key, 8, device=device).numpy())
        np.testing.assert_array_equal(
            rng.bernoulli(seed, 8, p=np.float16(0.5), device=device).numpy(), draws.numpy() < 0.5
        )
        for sample in (rng.uniform, rng.normal, rng.bernoulli):
            assert sample(0, (2, 0), offset=1 << 64, device=device).numpy().shape == (2, 0)
