import math
from fractions import Fraction

import numpy as np
import pytest

import krn
import krn.rng as rng
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.distributions import PhiloxKey, bernoulli, normal, uniform
from krn.errors import TargetError
from krn.runtime.host import Device

from .test_helpers_rng import threefry_reference

MASK = 0xFFFFFFFF
M0, M1 = 0xD2511F53, 0xCD9E8D57
W0, W1 = 0x9E3779B9, 0xBB67AE85
KNOWN_ANSWERS = (
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((MASK,) * 4, (MASK, MASK), (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
    ),
)


def philox_oracle(counter: tuple[int, ...], key: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Philox-4x32-10 in Python integers: ten rounds, and the key bumped before every round after the first."""
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for round_index in range(10):
        if round_index:
            k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
        product0, product1 = M0 * c0, M1 * c2
        c0, c1, c2, c3 = (product1 >> 32) ^ c1 ^ k0, product1 & MASK, (product0 >> 32) ^ c3 ^ k1, product0 & MASK
    return c0, c1, c2, c3


@kernel
def philox_words(
    c0: Vector[T.u32],
    c1: Vector[T.u32],
    c2: Vector[T.u32],
    c3: Vector[T.u32],
    k0: Vector[T.u32],
    k1: Vector[T.u32],
    w0: Vector[T.u32],
    w1: Vector[T.u32],
    w2: Vector[T.u32],
    w3: Vector[T.u32],
) -> None:
    for i in items(c0):
        w0[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 0)
        w1[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 1)
        w2[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 2)
        w3[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 3)


@kernel
def philox_wide(c0: Vector[T.u64], out: Vector[T.u32]) -> None:
    for i in items(c0):
        out[i] = rng.philox4x32(c0[i], c0[i], c0[i], c0[i], c0[i], c0[i], 0)


@kernel
def signed_index(out: Vector[T.f32], index: T.i64) -> None:
    for i in items(out):
        out[i] = rng.uniform_at(index, T.u64(0))


@kernel
def indexed_uniform(out: Vector[T.f32], seed: T.u64) -> None:
    for i in items(out):
        out[i] = rng.uniform_at(i, seed)


@kernel
def selected_philox(out: Vector[T.u32], word: T.i32) -> None:
    for i in items(out):
        z = T.u32(0)
        out[i] = rng.philox4x32(z, z, z, z, z, z, word)


@kernel
def selected_threefry(out: Vector[T.u64], word: T.i32) -> None:
    for i in items(out):
        z = T.u64(0)
        out[i] = rng.threefry2x64_20(z, z, z, z, word)


def draw_blocks(device: Device, counters: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """The four words of each block, shape (blocks, 4), drawn on `device` by one thread per block."""
    with device:
        columns = [np.ascontiguousarray(counters[:, j]) for j in range(4)]
        key_columns = [np.ascontiguousarray(keys[:, j]) for j in range(2)]
        words = [np.zeros(counters.shape[0], np.uint32) for _ in range(4)]
        philox_words(*columns, *key_columns, *words, launch=Items(counters.shape[0]))
        return np.stack(words, axis=1)


def seeded_blocks(seed: int, blocks: int) -> tuple[np.ndarray, np.ndarray]:
    rng_seed = np.random.default_rng(seed)
    return rng_seed.integers(0, 2**32, (blocks, 4), dtype=np.uint32), rng_seed.integers(
        0, 2**32, (blocks, 2), dtype=np.uint32
    )


def test_the_oracle_reproduces_the_published_known_answer_blocks() -> None:
    for counter, key, answer in KNOWN_ANSWERS:
        assert philox_oracle(counter, key) == answer, (counter, key)


@pytest.mark.parametrize(
    ("dtype", "draw", "words"),
    (
        (T.u32, selected_philox, KNOWN_ANSWERS[0][2]),
        (T.u64, selected_threefry, threefry_reference(0, 0, 0, 0)),
    ),
)
def test_runtime_word_selectors_check_both_bounds_on_each_device(dtype, draw, words) -> None:
    for device in krn.devices():
        out = krn.empty(1, dtype=dtype, device=device)
        for lane, word in enumerate(words):
            draw(out, lane)
            assert out.numpy().item() == word
        for bad in (-1, len(words)):
            with pytest.raises(IndexError, match="word must be in"):
                draw(out, bad)
                device.sync()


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


def test_the_known_answer_blocks_match_on_every_device() -> None:
    counters = np.array([c for c, _, _ in KNOWN_ANSWERS], np.uint32)
    keys = np.array([k for _, k, _ in KNOWN_ANSWERS], np.uint32)
    want = np.array([answer for _, _, answer in KNOWN_ANSWERS], np.uint32)
    for device in krn.devices():
        assert np.array_equal(draw_blocks(device, counters, keys), want), device.target.arch


def test_seeded_blocks_match_the_oracle_in_all_four_words_on_every_device() -> None:
    counters, keys = seeded_blocks(5, 2000)
    want = np.array(
        [philox_oracle(tuple(map(int, c)), tuple(map(int, k))) for c, k in zip(counters, keys, strict=True)], np.uint32
    )
    for device in krn.devices():
        assert np.array_equal(draw_blocks(device, counters, keys), want), device.target.arch


def test_a_second_launch_reproduces_every_word_and_a_new_key_changes_every_word_on_every_device() -> None:
    counters, keys = seeded_blocks(7, 512)
    changed = keys.copy()
    changed[:, 0] ^= np.uint32(1)
    for device in krn.devices():
        first = draw_blocks(device, counters, keys)
        assert np.array_equal(draw_blocks(device, counters, keys), first), device.target.arch
        assert not np.any(draw_blocks(device, counters, changed) == first), device.target.arch


def test_a_counter_of_another_width_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with device:
            values = krn.tensor(np.arange(4, dtype=np.uint64), device=device)
            out = krn.empty(4, dtype=T.u32, device=device)
            with pytest.raises(TargetError, match="philox4x32 works on u32 words"):
                philox_wide(values, out, launch=Items(4))


@pytest.mark.parametrize(("offset", "count"), [(0, 15), ((1 << 34) - 3, 15), ((1 << 64) - 15, 15)])
def test_uniform_tensor_replays_across_devices_and_offsets(offset: int, count: int) -> None:
    key = PhiloxKey(seed=0xFEDCBA9876543210)
    expected = []
    for index in range(offset, offset + count):
        block, lane = divmod(index, 4)
        raw = philox_oracle((block & MASK, block >> 32, 0, 0), (key.seed & MASK, key.seed >> 32))
        expected.append((raw[lane] >> 8) * 2.0**-24)
    devices = tuple(krn.devices())
    for device in devices:
        whole = uniform(key, (3, 5), offset=offset, device=device)
        np.testing.assert_array_equal(whole.numpy(), np.array(expected, np.float32).reshape(3, 5))
        assert uniform(key, (), offset=offset, device=device).numpy().item() == expected[0]
        assert uniform(key, (3, 0), device=device).numpy().shape == (3, 0)
    first = uniform(key, 7, offset=offset, device=devices[0]).numpy()
    second = uniform(key, count - 7, offset=offset + 7, device=devices[-1]).numpy()
    np.testing.assert_array_equal(np.concatenate((first, second)), expected)


def test_signed_index_checks_negatives_and_matches_unsigned_draws() -> None:
    for device in krn.devices():
        out = krn.empty(1, dtype=T.f32, device=device)
        signed_index(out, 7)
        np.testing.assert_array_equal(out.numpy(), rng.uniform(0, 1, offset=7, device=device).numpy())
        with pytest.raises(OverflowError):
            signed_index(out, -1)
            device.sync()


def test_random_and_tensor_constructors_accept_the_same_shape_inputs() -> None:
    for device in krn.devices():
        assert krn.empty(np.int64(3), dtype=T.f32, device=device).shape == (3,)
        assert krn.zeros([2, 0], dtype=T.f32, device=device).shape == (2, 0)
        assert krn.full(iter((2, 3)), 4, dtype=T.f32, device=device).shape == (2, 3)
        shape = np.array([2, 3])
        expected = rng.uniform(7, (2, 3), device=device).numpy()
        np.testing.assert_array_equal(rng.uniform(7, shape, device=device).numpy(), expected)
        with pytest.raises(TypeError, match="integer extents"):
            krn.ones(b"", device=device)


def test_uniform_refuses_invalid_stream_coordinates() -> None:
    for seed in (-1, 1 << 64):
        with pytest.raises(ValueError, match="64-bit seed"):
            PhiloxKey(seed=seed)
    with pytest.raises(ValueError, match="sample indices"):
        uniform(PhiloxKey(seed=0), 2, offset=(1 << 64) - 1)
    for shape, start in ((0, -1), (1, 1 << 64), (0, (1 << 64) + 1)):
        with pytest.raises(ValueError, match="sample indices"):
            rng.uniform(0, shape, offset=start)
    with pytest.raises(ValueError, match="64-bit seed"):
        rng.normal(-1, 0)
    for shape in (-1, (-1, -2), (0, -1)):
        with pytest.raises(ValueError, match="nonnegative extents"):
            uniform(PhiloxKey(seed=0), shape)


def test_deriving_philox_keys_preserves_order_and_separates_operations() -> None:
    root = PhiloxKey(seed=0)
    assert root.split(0) == ()
    assert root.split()[0] == PhiloxKey(seed=0xABD26F80A2139A24, stream=0xCCDC8002FFD4039C)
    assert root.fold_in(0) == PhiloxKey(seed=0x01597B98A42422B1, stream=0x46F8C2861D75DA3E)
    assert len(set(root.split(8))) == 8
    assert root.split(8)[:2] == root.split()
    assert root.fold_in(1).fold_in(2) != root.fold_in(2).fold_in(1)
    assert root.fold_in(0) != PhiloxKey(seed=0, stream=1).fold_in(0)
    for value in (-1, 1 << 64):
        with pytest.raises(ValueError, match="label"):
            root.fold_in(value)
        with pytest.raises(ValueError, match="stream"):
            PhiloxKey(seed=0, stream=value)
    with pytest.raises(ValueError, match="split count"):
        root.split(-1)
    with pytest.raises(ValueError, match="split count"):
        root.split(1 << 64)


@pytest.mark.parametrize("p", [0.0, 1.0, 0.375, 1.5 / (1 << 32)])
def test_bernoulli_and_uniform_use_the_same_indexed_stream(p: float) -> None:
    key = PhiloxKey(seed=42).fold_in(19)
    offset = (1 << 34) - 3
    threshold = round(p * (1 << 32))
    expected = []
    for i in range(offset, offset + 33):
        block, lane = divmod(i, 4)
        counter = (block & MASK, block >> 32, key.stream & MASK, key.stream >> 32)
        expected.append(philox_oracle(counter, (key.seed & MASK, key.seed >> 32))[lane])
    for device in krn.devices():
        sample = bernoulli(key, (3, 11), p=p, offset=offset, device=device).numpy()
        assert sample.dtype == np.bool_
        np.testing.assert_array_equal(sample.ravel(), [word < threshold for word in expected])
        draws = uniform(key, 33, offset=offset, device=device).numpy()
        np.testing.assert_array_equal(draws, [(word >> 8) * 2.0**-24 for word in expected])
        assert bernoulli(key, (0, 3), device=device).numpy().shape == (0, 3)


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan"), float("inf")])
def test_bernoulli_refuses_invalid_probabilities_before_allocation(p: float) -> None:
    with pytest.raises(ValueError, match="probability"):
        bernoulli(PhiloxKey(seed=1), 0, p=p)


def test_bernoulli_threshold_rounds_the_input_once() -> None:
    half_word = Fraction(5, 2**33)
    assert rng.bernoulli_threshold(half_word) == 2
    assert rng.bernoulli_threshold(half_word + Fraction(1, 2**100)) == 3


def test_normal_matches_indexed_pairs_across_an_odd_split_and_counter_carry() -> None:
    key = PhiloxKey(seed=5).split(1)[0]
    offset = (1 << 34) - 5
    expected = []
    for i in range(offset, offset + 35):
        block, lane = divmod(i, 4)
        bits = philox_oracle(
            (block & MASK, block >> 32, key.stream & MASK, key.stream >> 32), (key.seed & MASK, key.seed >> 32)
        )
        radial, angular = [(bits[j] >> 8) * 2.0**-24 for j in (lane & 2, lane | 1)]
        radius = math.sqrt(-2 * math.log1p(-radial))
        expected.append(radius * (math.sin if i % 2 else math.cos)(math.tau * angular))
    for device in krn.devices():
        actual = normal(key, (5, 7), offset=offset, device=device).numpy().ravel()
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
        suffix = normal(key, 32, offset=offset + 3, device=device).numpy()
        np.testing.assert_array_equal(actual[3:], suffix)
