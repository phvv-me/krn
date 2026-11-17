"""The names of the CUDA Math API that `krn.math` took on 2026-11-16, on every device `krn.devices()` lists.

The float functions (`fdim`, `rcbrt`, `rhypot`, the lengths of three and four values with their reciprocals,
`sincospi`, `scalbln`) are checked against NumPy's float64 result of the same float32 operands, in units of the last
place. The directed differences are checked against the exact difference as a fraction, so no rounding stands between
the device and the answer. The integer intrinsics (`umul24`, `sad`, `usad`, the byte swaps, `fns`) are checked bit for
bit, `fns` against the search its definition spells out."""

from fractions import Fraction

import numpy as np

import krn
from krn import Vector, items, kernel, math
from krn import types as T


@kernel
def floats(a: Vector[T.f32], b: Vector[T.f32], c: Vector[T.f32], d: Vector[T.f32], out: Vector[T.f32], op: int) -> None:
    for i in items(a.shape[0]):
        if op == 0:
            out[i] = math.fdim(a[i], b[i])
        elif op == 1:
            out[i] = math.rcbrt(a[i])
        elif op == 2:
            out[i] = math.rhypot(a[i], b[i])
        elif op == 3:
            out[i] = math.norm3d(a[i], b[i], c[i])
        elif op == 4:
            out[i] = math.norm4d(a[i], b[i], c[i], d[i])
        elif op == 5:
            out[i] = math.rnorm3d(a[i], b[i], c[i])
        elif op == 6:
            out[i] = math.rnorm4d(a[i], b[i], c[i], d[i])
        else:
            out[i] = math.scalbln(a[i], T.i32(3))


@kernel
def turned(x: Vector[T.f32], sine: Vector[T.f32], cosine: Vector[T.f32], each: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        s, c = math.sincospi(x[i])
        sine[i] = s
        cosine[i] = c
        each[i] = math.sinpi(x[i]) + math.cospi(x[i])


@kernel
def differences(
    a: Vector[T.f32], b: Vector[T.f32], down: Vector[T.f32], up: Vector[T.f32], zero: Vector[T.f32]
) -> None:
    for i in items(a.shape[0]):
        down[i] = math.sub(a[i], b[i], T.rd)
        up[i] = math.sub(a[i], b[i], T.ru)
        zero[i] = math.sub(a[i], b[i], T.rz)


@kernel
def integers(
    x: Vector[T.u32],
    y: Vector[T.u32],
    z: Vector[T.u32],
    s: Vector[T.i32],
    t: Vector[T.i32],
    out: Vector[T.u32],
    op: int,
) -> None:
    for i in items(x.shape[0]):
        if op == 0:
            out[i] = math.umul24(x[i], y[i])
        elif op == 1:
            out[i] = math.sad(s[i], t[i], z[i])
        elif op == 2:
            out[i] = math.usad(x[i], y[i], z[i])
        elif op == 3:
            out[i] = math.bswap32(x[i])
        else:
            out[i] = math.fns(x[i], y[i], s[i])


@kernel
def swapped(short: Vector[T.u16], long: Vector[T.u64], out_short: Vector[T.u16], out_long: Vector[T.u64]) -> None:
    for i in items(short.shape[0]):
        out_short[i] = math.bswap16(short[i])
        out_long[i] = math.bswap64(long[i])


def find_nth_set(mask: int, base: int, offset: int) -> int:
    """The search CUDA defines for `__fns`.

    It goes from bit `base`, upward or downward, to the |offset|-th set bit."""
    base &= 31
    if offset == 0:
        return base if (mask >> base) & 1 else 0xFFFFFFFF
    position, left, step = base, abs(offset) - 1, 1 if offset > 0 else -1
    while 0 <= position < 32:
        if (mask >> position) & 1:
            if left == 0:
                return position
            left -= 1
        position += step
    return 0xFFFFFFFF


def float_operands(count: int = 3000) -> tuple[np.ndarray, ...]:
    """Four float32 vectors of 144 + `count` operands.

    They hold every pairing of the special values, then a seeded sample over six decades."""
    rng = np.random.default_rng(2026)
    special = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 3.0e38, 1e-30, 2.5, -8.0, 27.0], np.float32)
    spread = [(rng.standard_normal(count) * 10.0 ** rng.uniform(-3, 3, count)).astype(np.float32) for _ in range(2)]
    a = np.concatenate([np.repeat(special, special.size), spread[0]])
    b = np.concatenate([np.tile(special, special.size), spread[1]])
    return a, b, np.roll(a, 5), np.roll(b, 9)


def last_places(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """The error of each float32 value in units of the last place of its float64 reference."""
    return np.abs(got.astype(np.float64) - want) / np.spacing(np.abs(want).astype(np.float32)).astype(np.float64)


def test_the_float_names_are_within_three_last_places_of_numpy_on_every_device() -> None:
    a, b, c, d = float_operands()
    wide = [value.astype(np.float64) for value in (a, b, c, d)]
    with np.errstate(all="ignore"):
        length3 = np.sqrt(wide[0] ** 2 + wide[1] ** 2 + wide[2] ** 2)
        length3[np.isinf(wide[0]) | np.isinf(wide[1]) | np.isinf(wide[2])] = np.inf  # an infinity wins over a NaN
        length4 = np.sqrt(length3**2 + wide[3] ** 2)
        length4[np.isinf(length3) | np.isinf(wide[3])] = np.inf
        unordered = np.isnan(wide[0]) | np.isnan(wide[1])
        wants = {
            "fdim": np.where(unordered, np.nan, np.where(wide[0] > wide[1], wide[0] - wide[1], 0.0)),
            "rcbrt": 1 / np.cbrt(wide[0]),
            "rhypot": 1 / np.hypot(wide[0], wide[1]),
            "norm3d": length3,
            "norm4d": length4,
            "rnorm3d": 1 / length3,
            "rnorm4d": 1 / length4,
            "scalbln": wide[0] * 8,
        }
    for device in krn.devices():
        for op, (name, want) in enumerate(wants.items()):
            out = np.zeros_like(a)
            floats[device](a, b, c, d, out, op)
            rounded = want.astype(np.float32)
            assert np.array_equal(np.isnan(out), np.isnan(want)), (device.target.arch, name, "NaN")
            assert np.array_equal(np.isinf(out), np.isinf(rounded)), (device.target.arch, name, "infinity")
            kept = np.isfinite(rounded) & (np.abs(want) > 1e-37)  # above the subnormals, which a device may flush
            assert last_places(out[kept], want[kept]).max() <= 3, (device.target.arch, name)


def test_sincospi_is_the_pair_of_sinpi_and_cospi_on_every_device() -> None:
    x = np.concatenate([np.arange(-8, 8.5, 0.5), np.random.default_rng(5).uniform(-40, 40, 2000)]).astype(np.float32)
    angle = np.pi * np.fmod(x.astype(np.float64), 2.0)
    for device in krn.devices():
        sine, cosine, each = (np.zeros_like(x) for _ in range(3))
        turned[device](x, sine, cosine, each)
        assert np.array_equal(sine + cosine, each), device.target.arch  # the bits of the two functions called apart
        assert np.allclose(sine, np.sin(angle), rtol=0, atol=4e-7), device.target.arch
        assert np.allclose(cosine, np.cos(angle), rtol=0, atol=4e-7), device.target.arch


def test_a_directed_difference_is_the_neighbor_of_the_exact_one_on_its_side_on_every_device() -> None:
    rng = np.random.default_rng(11)
    a = np.concatenate(
        [[1.0, -1.0, 1e-30, 2.5, 0.0, -0.0, 3.0], rng.standard_normal(600) * 10.0 ** rng.uniform(-4, 4, 600)]
    )
    b = np.concatenate(
        [[1e-30, 1e-30, -1.0, 2.5, 0.0, 0.0, 1.0], rng.standard_normal(600) * 10.0 ** rng.uniform(-4, 4, 600)]
    )
    a, b = a.astype(np.float32), b.astype(np.float32)
    exact = [Fraction(float(x)) - Fraction(float(y)) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        down, up, zero = (np.zeros_like(a) for _ in range(3))
        differences[device](a, b, down, up, zero)
        for index, value in enumerate(exact):
            low, high = Fraction(float(down[index])), Fraction(float(up[index]))
            assert low <= value <= high, (device.target.arch, a[index], b[index], down[index], up[index])
            # the two results are one value when the difference is exact, and neighbors when it is not
            step = float(np.nextafter(down[index], np.float32(np.inf)))
            assert high == low or float(up[index]) == step, (device.target.arch, a[index], b[index])
            toward = down[index] if value >= 0 else up[index]
            assert zero[index] == toward, (device.target.arch, a[index], b[index], zero[index])
        assert not np.signbit(up[4]) and np.signbit(down[4]), device.target.arch  # 0 - 0 is +0, and -0 rounding down


def test_the_integer_intrinsics_match_their_definitions_bit_for_bit_on_every_device() -> None:
    rng = np.random.default_rng(3)
    x, y, z = (rng.integers(0, 2**32, 3000, dtype=np.uint64).astype(np.uint32) for _ in range(3))
    s, t = (rng.integers(-(2**31), 2**31, 3000).astype(np.int32) for _ in range(2))
    s[:1500] = rng.integers(-34, 35, 1500)  # the counts `fns` searches by
    x[:8], y[:8], s[:8] = 0x80000001, [0, 31, 0, 31, 5, 37, 0, 31], [1, -1, 2, -2, 0, 1, 0, 0]
    wants = [
        ((x.astype(np.uint64) & 0xFFFFFF) * (y.astype(np.uint64) & 0xFFFFFF)).astype(np.uint32),
        (np.abs(s.astype(np.int64) - t.astype(np.int64)) + z.astype(np.int64)).astype(np.uint32),
        (np.abs(x.astype(np.int64) - y.astype(np.int64)) + z.astype(np.int64)).astype(np.uint32),
        x.byteswap(),
        np.array([find_nth_set(int(m), int(p), int(n)) for m, p, n in zip(x, y, s, strict=True)], np.uint32),
    ]
    short = rng.integers(0, 2**16, 1000).astype(np.uint16)
    long = rng.integers(0, 2**63, 1000, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    for device in krn.devices():
        for op, (name, want) in enumerate(zip(("umul24", "sad", "usad", "bswap32", "fns"), wants, strict=True)):
            out = np.zeros_like(x)
            integers[device](x, y, z, s, t, out, op)
            wrong = np.flatnonzero(out != want)[:3]
            assert wrong.size == 0, (device.target.arch, name, x[wrong], y[wrong], s[wrong], out[wrong], want[wrong])
        out_short, out_long = np.zeros_like(short), np.zeros_like(long)
        swapped[device](short, long, out_short, out_long)
        assert np.array_equal(out_short, short.byteswap()), device.target.arch
        assert np.array_equal(out_long, long.byteswap()), device.target.arch
