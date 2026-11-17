"""The counter and stream generators of `krn.rng` (Threefry-2x64-20, PCG-XSH-RR 64/32, Squares32), the uniform floats
from random bits and fastrange, on every device `krn.devices()` lists. Each result must equal an independent Python
implementation of the algorithm, bit for bit. Two published vectors are checked as well: Random123's Threefry-2x64-20
known answer for the zero counter and key, and the pcg-c demo's first outputs for seed 42 and sequence 54. Float64
uniforms run where the target has FLOAT64; a target without it refuses the name by name, which the test asserts."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature

M64 = (1 << 64) - 1
M32 = (1 << 32) - 1
ROTATIONS = (16, 42, 12, 31, 16, 32, 24, 21)
PARITY = 0x1BD11BDAA9FC1A22
PCG_MULTIPLIER = 6364136223846793005


@kernel
def threefry_word0_each(
    c0: Vector[T.u64], c1: Vector[T.u64], k0: Vector[T.u64], k1: Vector[T.u64], out: Vector[T.u64]
) -> None:
    for i in items(c0.shape[0]):
        out[i] = krn.rng.threefry2x64_20(c0[i], c1[i], k0[i], k1[i], 0)


@kernel
def threefry_word1_each(
    c0: Vector[T.u64], c1: Vector[T.u64], k0: Vector[T.u64], k1: Vector[T.u64], out: Vector[T.u64]
) -> None:
    for i in items(c0.shape[0]):
        out[i] = krn.rng.threefry2x64_20(c0[i], c1[i], k0[i], k1[i], 1)


@kernel
def pcg_each(state: Vector[T.u64], inc: Vector[T.u64], next_state: Vector[T.u64], out: Vector[T.u32]) -> None:
    for i in items(state.shape[0]):
        step = krn.rng.pcg32(state[i], inc[i])
        next_state[i] = step[0]
        out[i] = step[1]


@kernel
def squares_each(counter: Vector[T.u64], key: Vector[T.u64], out: Vector[T.u32]) -> None:
    for i in items(counter.shape[0]):
        out[i] = krn.rng.squares32(counter[i], key[i])


@kernel
def uniform32_each(bits: Vector[T.u32], out: Vector[T.f32]) -> None:
    for i in items(bits.shape[0]):
        out[i] = krn.rng.uniform_f32(bits[i])


@kernel
def uniform64_each(bits: Vector[T.u64], out: Vector[T.f64]) -> None:
    for i in items(bits.shape[0]):
        out[i] = krn.rng.uniform_f64(bits[i])


@kernel
def fastrange_each(x: Vector[T.u32], n: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = krn.rng.fastrange(x[i], n[i])


def threefry_reference(c0: int, c1: int, k0: int, k1: int) -> tuple[int, int]:
    keys = [k0, k1, k0 ^ k1 ^ PARITY]
    x0, x1 = (c0 + keys[0]) & M64, (c1 + keys[1]) & M64
    for r in range(20):
        rotation = ROTATIONS[r % 8]
        x0 = (x0 + x1) & M64
        x1 = (((x1 << rotation) | (x1 >> (64 - rotation))) & M64) ^ x0
        if (r + 1) % 4 == 0:
            s = (r + 1) // 4
            x0 = (x0 + keys[s % 3]) & M64
            x1 = (x1 + keys[(s + 1) % 3] + s) & M64
    return x0, x1


def pcg_reference(state: int, inc: int) -> tuple[int, int]:
    old = state
    xorshifted = (((old >> 18) ^ old) >> 27) & M32
    rotation = old >> 59
    out = ((xorshifted >> rotation) | (xorshifted << ((-rotation) & 31))) & M32
    return (old * PCG_MULTIPLIER + inc) & M64, out


def squares_reference(counter: int, key: int) -> int:
    x = (counter * key) & M64
    y = x
    z = (y + key) & M64
    for addend in (y, z, y):
        x = (x * x + addend) & M64
        x = ((x >> 32) | (x << 32)) & M64
    return ((x * x + z) & M64) >> 32


def wide(rng: np.random.Generator, count: int) -> np.ndarray:
    return rng.integers(0, M64, count, dtype=np.uint64, endpoint=True)


def test_threefry_matches_random123_and_its_definition_on_every_device() -> None:
    zero = np.zeros(1, np.uint64)
    rng = np.random.default_rng(601)
    c0, c1, k0, k1 = wide(rng, 300), wide(rng, 300), wide(rng, 300), wide(rng, 300)
    want = [threefry_reference(int(a), int(b), int(c), int(d)) for a, b, c, d in zip(c0, c1, k0, k1, strict=True)]
    want0 = np.array([w[0] for w in want], np.uint64)
    want1 = np.array([w[1] for w in want], np.uint64)
    for device in krn.devices():
        assert threefry_reference(0, 0, 0, 0) == (0xC2B6E3A8C2C69865, 0x6F81ED42F350084D)
        out = np.zeros(1, np.uint64)
        threefry_word0_each[device](zero, zero, zero, zero, out, launch=Items(1))
        assert int(out[0]) == 0xC2B6E3A8C2C69865, ("threefry word 0", device)
        threefry_word1_each[device](zero, zero, zero, zero, out, launch=Items(1))
        assert int(out[0]) == 0x6F81ED42F350084D, ("threefry word 1", device)
        out = np.zeros(c0.size, np.uint64)
        threefry_word0_each[device](c0, c1, k0, k1, out, launch=Items(c0.size))
        assert np.array_equal(out, want0), ("threefry word 0 random", device)
        threefry_word1_each[device](c0, c1, k0, k1, out, launch=Items(c0.size))
        assert np.array_equal(out, want1), ("threefry word 1 random", device)


def test_pcg32_matches_the_pcg_c_demo_and_its_definition_on_every_device() -> None:
    seed, sequence = 42, 54
    inc = ((sequence << 1) | 1) & M64
    state, _ = pcg_reference(0, inc)
    state = (state + seed) & M64
    state, _ = pcg_reference(state, inc)
    demo = []
    for device in krn.devices():
        chain = state
        observed = []
        for _ in range(6):
            next_state = np.zeros(1, np.uint64)
            out = np.zeros(1, np.uint32)
            pcg_each[device](np.array([chain], np.uint64), np.array([inc], np.uint64), next_state, out, launch=Items(1))
            observed.append(int(out[0]))
            chain = int(next_state[0])
        assert observed == [0xA15C02B7, 0x7B47F409, 0xBA1D3330, 0x83D2F293, 0xBFA4784B, 0xCBED606E], (device, observed)
        demo.append(observed)
    rng = np.random.default_rng(602)
    states, incs = wide(rng, 300), (wide(rng, 300) | np.uint64(1))
    want = [pcg_reference(int(s), int(i)) for s, i in zip(states, incs, strict=True)]
    for device in krn.devices():
        next_state = np.zeros(states.size, np.uint64)
        out = np.zeros(states.size, np.uint32)
        pcg_each[device](states, incs, next_state, out, launch=Items(states.size))
        assert np.array_equal(next_state, np.array([w[0] for w in want], np.uint64)), ("pcg state", device)
        assert np.array_equal(out, np.array([w[1] for w in want], np.uint32)), ("pcg output", device)


def test_squares32_matches_its_definition_on_every_device() -> None:
    rng = np.random.default_rng(603)
    counter, key = wide(rng, 400), wide(rng, 400) | np.uint64(1)
    want = np.array([squares_reference(int(c), int(k)) for c, k in zip(counter, key, strict=True)], np.uint32)
    for device in krn.devices():
        out = np.zeros(counter.size, np.uint32)
        squares_each[device](counter, key, out, launch=Items(counter.size))
        assert np.array_equal(out, want), ("squares32", device)


def test_uniform_floats_and_fastrange_match_their_definitions_on_every_device() -> None:
    rng = np.random.default_rng(604)
    bits32 = rng.integers(0, M32, 2000, dtype=np.uint64, endpoint=True).astype(np.uint32)
    bits64 = wide(rng, 2000)
    x = rng.integers(0, M32, 2000, dtype=np.uint64, endpoint=True).astype(np.uint32)
    n = rng.integers(1, 1000, 2000, dtype=np.uint64, endpoint=True).astype(np.uint32)
    want32 = (bits32 >> np.uint32(8)).astype(np.float32) * np.float32(2.0**-24)
    want_range = np.array([(int(a) * int(b)) >> 32 for a, b in zip(x, n, strict=True)], np.uint32)
    for device in krn.devices():
        out = np.zeros(bits32.size, np.float32)
        uniform32_each[device](bits32, out, launch=Items(bits32.size))
        assert np.array_equal(out, want32), ("uniform_f32", device)
        assert bool(np.all((out >= 0.0) & (out < 1.0))), ("uniform_f32 range", device)
        out = np.zeros(x.size, np.uint32)
        fastrange_each[device](x, n, out, launch=Items(x.size))
        assert np.array_equal(out, want_range), ("fastrange", device)
        assert bool(np.all(out < n)), ("fastrange bound", device)
        if Feature.FLOAT64 in device.target.features:
            out64 = np.zeros(bits64.size, np.float64)
            uniform64_each[device](bits64, out64, launch=Items(bits64.size))
            want64 = (bits64 >> np.uint64(11)).astype(np.float64) * 2.0**-53
            assert np.array_equal(out64, want64), ("uniform_f64", device)


def test_float64_uniforms_are_refused_by_name_where_the_target_lacks_it() -> None:
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            continue
        with pytest.raises(TargetError, match=r"f64 is not available on ") as refused:
            uniform64_each[device](np.zeros(4, np.uint64), np.zeros(4, np.float64), launch=Items(4))
        assert "Instead:" in str(refused.value), str(refused.value)
