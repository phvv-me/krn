"""The integer intrinsics hadd, uhadd, mul24, mulhi, umulhi, mul64hi, umul64hi, vsads and vsadu on every device
`krn.devices()` lists. Each result must equal exact integer arithmetic in Python, bit for bit: every pair of the edge
values of the type, then seeded random pairs over its full range. Integers have no rounding, so the bound is zero."""

import numpy as np

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T

MASK32 = 0xFFFFFFFF


@kernel
def hadd_each(x: Vector[T.i32], y: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.hadd(x[i], y[i])


@kernel
def uhadd_each(x: Vector[T.u32], y: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.uhadd(x[i], y[i])


@kernel
def mul24_each(x: Vector[T.i32], y: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.mul24(x[i], y[i])


@kernel
def mulhi_each(x: Vector[T.i32], y: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.mulhi(x[i], y[i])


@kernel
def umulhi_each(x: Vector[T.u32], y: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.umulhi(x[i], y[i])


@kernel
def mul64hi_each(x: Vector[T.i64], y: Vector[T.i64], out: Vector[T.i64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.mul64hi(x[i], y[i])


@kernel
def umul64hi_each(x: Vector[T.u64], y: Vector[T.u64], out: Vector[T.u64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.umul64hi(x[i], y[i])


@kernel
def vsads_each(a: Vector[T.i32], b: Vector[T.i32], c: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.vsads(a[i], b[i], c[i])


@kernel
def vsadu_each(a: Vector[T.u32], b: Vector[T.u32], c: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.vsadu(a[i], b[i], c[i])


def pairs(rng: np.random.Generator, edges: list[int], dtype: type[np.integer], count: int = 2000):
    """Every pair of the edge values, then `count` seeded random pairs over the full range of dtype."""
    info = np.iinfo(dtype)
    grid_x, grid_y = np.meshgrid(np.array(edges, dtype), np.array(edges, dtype))
    random_x = rng.integers(info.min, info.max, count, dtype=dtype, endpoint=True)
    random_y = rng.integers(info.min, info.max, count, dtype=dtype, endpoint=True)
    return (
        np.concatenate([grid_x.ravel(), random_x]).astype(dtype),
        np.concatenate([grid_y.ravel(), random_y]).astype(dtype),
    )


def signed_low_32(value: int) -> int:
    value &= MASK32
    return value - (1 << 32) if value >= 1 << 31 else value


def signed_byte(value: int, lane: int) -> int:
    byte = (value >> (8 * lane)) & 0xFF
    return byte - 256 if byte >= 128 else byte


def sign_extend_24(value: int) -> int:
    value &= 0xFFFFFF
    return value - (1 << 24) if value >= 1 << 23 else value


def test_halving_adds_match_exact_integers_on_every_device() -> None:
    rng = np.random.default_rng(401)
    edges_i32 = [0, 1, -1, 2, -2, 0x7FFFFFFF, -0x80000000, 0x7FFFFF, 0x800000, -0x800000]
    edges_u32 = [0, 1, 2, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0xFFFFFF, 0x1000000]
    x, y = pairs(rng, edges_i32, np.int32)
    ux, uy = pairs(rng, edges_u32, np.uint32)
    want_signed = np.array([(int(a) + int(b)) >> 1 for a, b in zip(x, y, strict=True)], np.int64).astype(np.int32)
    want_unsigned = np.array([(int(a) + int(b)) >> 1 for a, b in zip(ux, uy, strict=True)], np.int64).astype(np.uint32)
    for device in krn.devices():
        out = np.zeros_like(x)
        hadd_each[device](x, y, out, launch=Items(x.size))
        assert np.array_equal(out, want_signed), ("hadd", device)
        out = np.zeros_like(ux)
        uhadd_each[device](ux, uy, out, launch=Items(ux.size))
        assert np.array_equal(out, want_unsigned), ("uhadd", device)


def test_low_and_high_products_match_exact_integers_on_every_device() -> None:
    rng = np.random.default_rng(402)
    edges_i32 = [0, 1, -1, 2, -2, 0x7FFFFF, 0x800000, -0x800000, 0xFFFFFF, 0x1000000, 2**31 - 1, -(2**31)]
    edges_u32 = [0, 1, 2, 0x7FFFFF, 0x800000, 0xFFFFFF, 0x1000000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]
    edges_i64 = [0, 1, -1, 2, -2, 2**32 - 1, 2**32, -(2**32), 2**62, -(2**63), 2**63 - 1]
    edges_u64 = [0, 1, 2, 2**32 - 1, 2**32, 2**63, 2**64 - 1, 0x123456789ABCDEF0]
    x, y = pairs(rng, edges_i32, np.int32)
    ux, uy = pairs(rng, edges_u32, np.uint32)
    x64, y64 = pairs(rng, edges_i64, np.int64)
    ux64, uy64 = pairs(rng, edges_u64, np.uint64)
    want_mul24 = np.array(
        [signed_low_32(sign_extend_24(int(a)) * sign_extend_24(int(b))) for a, b in zip(x, y, strict=True)], np.int32
    )
    want_mulhi = np.array([(int(a) * int(b)) >> 32 for a, b in zip(x, y, strict=True)], np.int64).astype(np.int32)
    want_umulhi = np.array([(int(a) * int(b)) >> 32 for a, b in zip(ux, uy, strict=True)], np.uint64).astype(np.uint32)
    want_mul64hi = np.array([(int(a) * int(b)) >> 64 for a, b in zip(x64, y64, strict=True)], np.int64)
    want_umul64hi = np.array([(int(a) * int(b)) >> 64 for a, b in zip(ux64, uy64, strict=True)], np.uint64)
    for device in krn.devices():
        out = np.zeros_like(x)
        mul24_each[device](x, y, out, launch=Items(x.size))
        assert np.array_equal(out, want_mul24), ("mul24", device)
        out = np.zeros_like(x)
        mulhi_each[device](x, y, out, launch=Items(x.size))
        assert np.array_equal(out, want_mulhi), ("mulhi", device)
        out = np.zeros_like(ux)
        umulhi_each[device](ux, uy, out, launch=Items(ux.size))
        assert np.array_equal(out, want_umulhi), ("umulhi", device)
        out = np.zeros_like(x64)
        mul64hi_each[device](x64, y64, out, launch=Items(x64.size))
        assert np.array_equal(out, want_mul64hi), ("mul64hi", device)
        out = np.zeros_like(ux64)
        umul64hi_each[device](ux64, uy64, out, launch=Items(ux64.size))
        assert np.array_equal(out, want_umul64hi), ("umul64hi", device)


def test_byte_absolute_difference_sums_match_exact_integers_on_every_device() -> None:
    rng = np.random.default_rng(403)
    edges_i32 = [0, 1, -1, 0x7F7F7F7F, -0x7F7F7F80, 0x01020304, -0x01020304, 0x80808080 - (1 << 32), 0x12345678]
    edges_u32 = [0, 1, 0x7F7F7F7F, 0x80808080, 0xFFFFFFFF, 0x01020304, 0xFEDCBA98, 0x12345678]
    a, b = pairs(rng, edges_i32, np.int32)
    ua, ub = pairs(rng, edges_u32, np.uint32)
    c = rng.integers(-(2**31), 2**31 - 1, a.size, dtype=np.int64, endpoint=True).astype(np.int32)
    uc = rng.integers(0, 2**32 - 1, ua.size, dtype=np.uint64, endpoint=True).astype(np.uint32)
    want_s = np.array(
        [
            signed_low_32(int(cv) + sum(abs(signed_byte(int(av), k) - signed_byte(int(bv), k)) for k in range(4)))
            for av, bv, cv in zip(a, b, c, strict=True)
        ],
        np.int32,
    )
    want_u = np.array(
        [
            (int(cv) + sum(abs(((int(av) >> (8 * k)) & 0xFF) - ((int(bv) >> (8 * k)) & 0xFF)) for k in range(4)))
            & MASK32
            for av, bv, cv in zip(ua, ub, uc, strict=True)
        ],
        np.uint32,
    )
    for device in krn.devices():
        out = np.zeros_like(a)
        vsads_each[device](a, b, c, out, launch=Items(a.size))
        assert np.array_equal(out, want_s), ("vsads", device)
        out = np.zeros_like(ua)
        vsadu_each[device](ua, ub, uc, out, launch=Items(ua.size))
        assert np.array_equal(out, want_u), ("vsadu", device)
