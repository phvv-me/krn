"""Half-precision atomics (f16 and bf16) on every device `krn.devices()` lists: many blocks update the two halves of one
32-bit word at once, and the totals equal NumPy exactly where the arithmetic is exact, and within a stated tolerance
where it is not.

`atomic.add`, `sub`, `max` and `min` take 16-bit floats through a 32-bit word compare-and-swap on the devices that have
no 16-bit instruction for them, so the two halves of a word are updated by one word-sized swap: a neighbour's update
must not be lost. The device is the Metal GPU on Apple and the CPU thread pool on the CPU backend.

Exact cases: integer values whose every partial sum is representable (f16 holds integers to 2048, bf16 to 256), dyadic
fractions k/8 whose partial sums stay below 256 (f16 holds them exactly), and max and min, which do not depend on the
order of their updates. The fractional add of random values is checked against a bound derived from the format and the
data, not fixed by hand. Each addition rounds to the nearest representable value, so an update of magnitude |s| moves
its half of the word by an error whose spread is 2**-p |s| / sqrt(3), with p the significand precision (11 for f16, 8
for bf16). The additions of one half form a random walk, so its spread is 2**-p * sqrt(sum of the squared partial sums
s_k / 3), and the bound is six of those spreads. The seed is fixed, so the inputs are the same on every run; the atomic
order is not, which is why the bound is a statistical one. The f16 case uses 512 values per word and the bf16 case 64:
at 512 bf16 values the spread is about 0.3 and six of them exceed any useful check. The bound is not a worst case: the
worst case of n additions is the sum of their half-ulps, which is far larger.
"""

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")  # the bfloat16 host type; a named skip where the package is absent

import krn  # noqa: E402 - after the named skip above
from krn import Items, Vector, atomic, items, kernel  # noqa: E402
from krn import types as T  # noqa: E402

F16 = np.float16
BF16 = ml_dtypes.bfloat16
SIGNIFICAND_BITS = {F16: 11, BF16: 8}  # p: a rounding moves a value by at most 2**-p of its magnitude
WALK_FACTOR = 6.0  # the bound is this many standard deviations of the rounding walk


@kernel
def add_f16(values: Vector[T.f16], totals: Vector[T.f16]) -> None:
    for i in items(values.shape[0]):
        atomic.add(totals, i % 2, values[i])


@kernel
def sub_f16(values: Vector[T.f16], totals: Vector[T.f16]) -> None:
    for i in items(values.shape[0]):
        atomic.sub(totals, i % 2, values[i])


@kernel
def max_f16(values: Vector[T.f16], totals: Vector[T.f16]) -> None:
    for i in items(values.shape[0]):
        atomic.max(totals, i % 2, values[i])


@kernel
def min_f16(values: Vector[T.f16], totals: Vector[T.f16]) -> None:
    for i in items(values.shape[0]):
        atomic.min(totals, i % 2, values[i])


@kernel
def add_bf16(values: Vector[T.bf16], totals: Vector[T.bf16]) -> None:
    for i in items(values.shape[0]):
        atomic.add(totals, i % 2, values[i])


@kernel
def sub_bf16(values: Vector[T.bf16], totals: Vector[T.bf16]) -> None:
    for i in items(values.shape[0]):
        atomic.sub(totals, i % 2, values[i])


@kernel
def max_bf16(values: Vector[T.bf16], totals: Vector[T.bf16]) -> None:
    for i in items(values.shape[0]):
        atomic.max(totals, i % 2, values[i])


@kernel
def min_bf16(values: Vector[T.bf16], totals: Vector[T.bf16]) -> None:
    for i in items(values.shape[0]):
        atomic.min(totals, i % 2, values[i])


KERNELS = {
    (F16, "add"): add_f16,
    (F16, "sub"): sub_f16,
    (F16, "max"): max_f16,
    (F16, "min"): min_f16,
    (BF16, "add"): add_bf16,
    (BF16, "sub"): sub_bf16,
    (BF16, "max"): max_bf16,
    (BF16, "min"): min_bf16,
}


def launch(kernel_fn, device, values: np.ndarray, initial: list[float], host: type) -> np.ndarray:
    """Two totals, one per parity of the index, updated by every element of `values` concurrently."""
    totals = np.array(initial, host)
    kernel_fn[device](values.astype(host), totals, launch=Items(values.size))
    return totals.astype(np.float64)


def parity_sums(values: np.ndarray) -> np.ndarray:
    """The sum of the elements at even and at odd positions, in float64: the exact total of each half of the word."""
    return np.array([values[0::2].astype(np.float64).sum(), values[1::2].astype(np.float64).sum()])


@pytest.mark.parametrize("host", [F16, BF16], ids=["f16", "bf16"])
def test_concurrent_add_of_integers_is_exact_for_both_halves_of_a_word_on_every_device(host: type) -> None:
    rng = np.random.default_rng(41)
    # f16 holds every integer to 2048 and bf16 to 256; the partial sums of these stay inside both.
    values = rng.integers(-8, 9, 4096) if host is F16 else rng.integers(0, 2, 200)
    want = parity_sums(values)
    for device in krn.devices():
        got = launch(KERNELS[(host, "add")], device, values, [0.0, 0.0], host)
        if got is not None:
            assert np.array_equal(got, want), (device.target.arch, host.__name__, got, want)


@pytest.mark.parametrize("host", [F16, BF16], ids=["f16", "bf16"])
def test_concurrent_sub_of_integers_is_exact_for_both_halves_of_a_word_on_every_device(host: type) -> None:
    rng = np.random.default_rng(43)
    values = rng.integers(-8, 9, 4096) if host is F16 else rng.integers(0, 2, 200)
    want = -parity_sums(values)
    for device in krn.devices():
        got = launch(KERNELS[(host, "sub")], device, values, [0.0, 0.0], host)
        if got is not None:
            assert np.array_equal(got, want), (device.target.arch, host.__name__, got, want)


@pytest.mark.parametrize("host", [F16, BF16], ids=["f16", "bf16"])
def test_concurrent_max_and_min_are_exact_for_both_halves_on_every_device(host: type) -> None:
    rng = np.random.default_rng(47)
    values = rng.standard_normal(4096).astype(np.float64) * 8
    for device in krn.devices():
        for op, start, reduce in (("max", -np.inf, np.max), ("min", np.inf, np.min)):
            got = launch(KERNELS[(host, op)], device, values, [start, start], host)
            if got is None:
                continue
            rounded = values.astype(host).astype(np.float64)
            want = np.array([reduce(rounded[0::2]), reduce(rounded[1::2])])
            assert np.array_equal(got, want), (device.target.arch, host.__name__, op, got, want)


def test_concurrent_add_of_dyadic_fractions_is_exact_for_f16_on_every_device() -> None:
    rng = np.random.default_rng(53)
    # k/8 for |k| <= 8: every partial sum over 256 values is a multiple of 1/8 below 256, which f16 holds exactly
    values = rng.integers(-8, 9, 256) / 8.0
    want = parity_sums(values)
    for device in krn.devices():
        got = launch(KERNELS[(F16, "add")], device, values, [0.0, 0.0], F16)
        assert got is not None
        assert np.array_equal(got, want), (device.target.arch, got, want)


def walk_bound(values: np.ndarray, host: type) -> np.ndarray:
    """Per half of the word, WALK_FACTOR standard deviations of the rounding walk of its additions, from the partial
    sums of that half in index order: 2**-p * sqrt(sum of s_k**2 / 3), with p from SIGNIFICAND_BITS."""
    rounded = values.astype(host).astype(np.float64)
    spreads = [
        2.0 ** -SIGNIFICAND_BITS[host] * np.sqrt(np.sum(np.cumsum(half) ** 2) / 3.0)
        for half in (rounded[0::2], rounded[1::2])
    ]
    return WALK_FACTOR * np.array(spreads)


@pytest.mark.parametrize("host", [F16, BF16], ids=["f16", "bf16"])
def test_concurrent_add_of_random_fractions_is_within_the_walk_bound_on_every_device(host: type) -> None:
    rng = np.random.default_rng(59)
    values = rng.uniform(-1.0, 1.0, 512 if host is F16 else 64)
    want = parity_sums(values.astype(host).astype(np.float64))
    bound = walk_bound(values, host)
    for device in krn.devices():
        got = launch(KERNELS[(host, "add")], device, values, [0.0, 0.0], host)
        if got is not None:
            error = np.abs(got - want)
            assert np.all(error <= bound), (device.target.arch, host.__name__, error, bound)
