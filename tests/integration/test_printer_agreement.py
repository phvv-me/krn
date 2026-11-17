"""The fast division, the signed packed average and the 16-bit packed lanes agree with an oracle on every device
`krn.devices()` lists. Each device check is read against an oracle of Python integers or NumPy, never against krn
itself."""

import numpy as np

import krn
from krn import Items
from tests.kernels import printer_kernels as kernels

N = 512


def _lanes(word: int, width: int) -> list[int]:
    """The signed lanes of a 32-bit word, low lane first."""
    mask = (1 << width) - 1
    values = [(word >> (k * width)) & mask for k in range(32 // width)]
    return [v - (1 << width) if v >= 1 << (width - 1) else v for v in values]


def _word(lanes: list[int], width: int) -> int:
    return sum((v & ((1 << width) - 1)) << (k * width) for k, v in enumerate(lanes))


def test_fast_div_is_the_printed_division_on_every_device() -> None:
    rng = np.random.default_rng(0)
    a = rng.uniform(0.5, 2.0, N).astype(np.float32)
    b = rng.uniform(0.5, 2.0, N).astype(np.float32)
    for device in krn.devices():
        out = np.zeros(N, np.float32)
        kernels.fast_div[device](a, b, out, launch=Items(N))
        np.testing.assert_allclose(out, a / b, rtol=1e-5, err_msg=device.target.arch)


def test_a_signed_packed_average_rounds_half_up_on_every_device() -> None:
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2**32, N, dtype=np.uint32)
    b = rng.integers(0, 2**32, N, dtype=np.uint32)
    expected = [
        _word([(x + y + 1) >> 1 for x, y in zip(_lanes(int(p), 8), _lanes(int(q), 8), strict=True)], 8)
        for p, q in zip(a, b, strict=True)
    ]
    for device in krn.devices():
        out = np.zeros(N, np.uint32)
        kernels.signed_average[device](a, b, out, launch=Items(N))
        assert out.tolist() == expected, device.target.arch


def test_sixteen_bit_packed_lanes_run_on_every_device() -> None:
    rng = np.random.default_rng(2)
    a = rng.integers(0, 2**32, N, dtype=np.uint32)
    b = rng.integers(0, 2**32, N, dtype=np.uint32)
    saturated = [
        _word([max(-32768, min(32767, x + y)) for x, y in zip(_lanes(int(p), 16), _lanes(int(q), 16), strict=True)], 16)
        for p, q in zip(a, b, strict=True)
    ]
    largest = [
        _word([max(x, y) for x, y in zip(_lanes(int(p), 16), _lanes(int(q), 16), strict=True)], 16)
        for p, q in zip(a, b, strict=True)
    ]
    for device in krn.devices():
        copied = np.zeros(N, np.uint32)
        kernels.copy_lanes[device](a, copied, launch=Items(N))
        assert copied.tolist() == a.tolist(), device.target.arch
        added = np.zeros(N, np.uint32)
        kernels.saturating_lanes[device](a, b, added, launch=Items(N))
        assert added.tolist() == saturated, device.target.arch
        top = np.zeros(N, np.uint32)
        kernels.maximum_lanes[device](a, b, top, launch=Items(N))
        assert top.tolist() == largest, device.target.arch
