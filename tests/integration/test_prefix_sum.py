import numpy as np

import krn

BLOCK = 1024
BOUNDARY = (1, 2, 3, 31, 32, 33, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 1, 3 * BLOCK, 65_537, 999_999, 1_000_000)
SAMPLE = tuple(int(n) for n in np.random.default_rng(101).integers(1, 1_000_001, 12))


def first_difference(out: np.ndarray, want: np.ndarray) -> list[int]:
    return np.flatnonzero(out != want)[:3].tolist()


def test_integer_prefix_sums_are_exact_with_wraparound_on_every_device() -> None:
    rng = np.random.default_rng(103)
    for device in krn.devices():
        for n in (*BOUNDARY, *SAMPLE):
            values = rng.integers(-(2**31), 2**31, n, dtype=np.int64).astype(np.int32)
            out = krn.tensor(values, device=device).cumsum(0).numpy()
            want = np.cumsum(values, dtype=np.int32)
            assert np.array_equal(out, want), (device.target.arch, n, first_difference(out, want))
