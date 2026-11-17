"""The hashes of `krn.hashlib` added for the helpers: the MurmurHash3 finalizers fmix32 and fmix64, FNV-1a over a 32-bit
and a 64-bit word, and CRC-32 over a byte range, on every device `krn.devices()` lists. Each result must equal an
independent Python implementation bit for bit. CRC-32 is also checked against zlib and against the published check
value of "123456789". A hash has no tolerance: the bound is zero."""

import zlib

import numpy as np

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.hashlib import crc32_bytes, fmix32, fmix64, fnv1a32, fnv1a64

M64 = (1 << 64) - 1
M32 = (1 << 32) - 1


@kernel
def fmix32_each(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fmix32(x[i])


@kernel
def fmix64_each(x: Vector[T.u64], out: Vector[T.u64]) -> None:
    for i in items(x.shape[0]):
        out[i] = fmix64(x[i])


@kernel
def fnv1a32_each(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fnv1a32(x[i])


@kernel
def fnv1a64_each(x: Vector[T.u64], out: Vector[T.u64]) -> None:
    for i in items(x.shape[0]):
        out[i] = fnv1a64(x[i])


@kernel
def crc32_whole(data: Vector[T.u8], out: Vector[T.u32]) -> None:
    out[0] = crc32_bytes(data, 0, data.shape[0])


@kernel
def crc32_inner(data: Vector[T.u8], out: Vector[T.u32]) -> None:
    out[0] = crc32_bytes(data, 3, data.shape[0] - 2)


def fmix32_reference(h: int) -> int:
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M32
    return h ^ (h >> 16)


def fmix64_reference(k: int) -> int:
    k ^= k >> 33
    k = (k * 0xFF51AFD7ED558CCD) & M64
    k ^= k >> 33
    k = (k * 0xC4CEB9FE1A85EC53) & M64
    return k ^ (k >> 33)


def fnv1a_reference(x: int, width: int) -> int:
    offset, prime, mask = (0x811C9DC5, 0x01000193, M32) if width == 4 else (0xCBF29CE484222325, 0x100000001B3, M64)
    h = offset
    for byte in x.to_bytes(width, "little"):
        h = ((h ^ byte) * prime) & mask
    return h


def test_fmix_finalizers_match_murmur3_on_every_device() -> None:
    assert fmix32_reference(0) == 0 and fmix64_reference(0) == 0
    rng = np.random.default_rng(701)
    edges32 = np.array([0, 1, M32, 0x80000000, 0x85EBCA6B], np.uint32)
    edges64 = np.array([0, 1, M64, 1 << 63, 0xFF51AFD7ED558CCD], np.uint64)
    x32 = np.concatenate([edges32, rng.integers(0, M32, 2000, dtype=np.uint64, endpoint=True).astype(np.uint32)])
    x64 = np.concatenate([edges64, rng.integers(0, M64, 2000, dtype=np.uint64, endpoint=True)])
    want32 = np.array([fmix32_reference(int(v)) for v in x32], np.uint32)
    want64 = np.array([fmix64_reference(int(v)) for v in x64], np.uint64)
    for device in krn.devices():
        out = np.zeros_like(x32)
        fmix32_each[device](x32, out, launch=Items(x32.size))
        assert np.array_equal(out, want32), ("fmix32", device)
        out = np.zeros_like(x64)
        fmix64_each[device](x64, out, launch=Items(x64.size))
        assert np.array_equal(out, want64), ("fmix64", device)


def test_fnv1a_matches_its_definition_on_every_device() -> None:
    rng = np.random.default_rng(702)
    x32 = np.concatenate(
        [np.array([0, 1, M32], np.uint32), rng.integers(0, M32, 2000, dtype=np.uint64, endpoint=True).astype(np.uint32)]
    )
    x64 = np.concatenate([np.array([0, 1, M64], np.uint64), rng.integers(0, M64, 2000, dtype=np.uint64, endpoint=True)])
    want32 = np.array([fnv1a_reference(int(v), 4) for v in x32], np.uint32)
    want64 = np.array([fnv1a_reference(int(v), 8) for v in x64], np.uint64)
    for device in krn.devices():
        out = np.zeros_like(x32)
        fnv1a32_each[device](x32, out, launch=Items(x32.size))
        assert np.array_equal(out, want32), ("fnv1a32", device)
        out = np.zeros_like(x64)
        fnv1a64_each[device](x64, out, launch=Items(x64.size))
        assert np.array_equal(out, want64), ("fnv1a64", device)


def test_crc32_matches_zlib_and_the_check_value_on_every_device() -> None:
    check = np.frombuffer(b"123456789", np.uint8).copy()
    rng = np.random.default_rng(703)
    data = rng.integers(0, 256, 5000, dtype=np.uint8)
    for device in krn.devices():
        out = np.zeros(1, np.uint32)
        crc32_whole[device](check, out, launch=Items(1))
        assert int(out[0]) == 0xCBF43926, ("crc32 check value", device)
        crc32_whole[device](data, out, launch=Items(1))
        assert int(out[0]) == zlib.crc32(data.tobytes()), ("crc32 whole", device)
        crc32_inner[device](data, out, launch=Items(1))
        assert int(out[0]) == zlib.crc32(data[3:-2].tobytes()), ("crc32 inner", device)
