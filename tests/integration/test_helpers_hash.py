import zlib

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.hashlib import CASTAGNOLI, IEEE, XZ, crc, fmix, fnv1a, rotl, rotr

M64 = (1 << 64) - 1
M32 = (1 << 32) - 1


@kernel
def rotations(words, counts, left, right) -> None:
    for i in items(words):
        left[i] = rotl(words[i], counts[i])
        right[i] = rotr(words[i], counts[i])


def test_word_rotations_wrap_runtime_counts_on_every_device() -> None:
    for kind in (np.uint32, np.uint64):
        width = np.iinfo(kind).bits
        mask = (1 << width) - 1
        counts = [0, 1, width - 1, width, width + 1, 2 * width, mask]
        word = (1 << (width - 1)) | 11
        words = np.full(len(counts), word, dtype=kind)
        for device in krn.devices():
            with device:
                left, right = np.zeros_like(words), np.zeros_like(words)
                rotations(words, np.array(counts, dtype=kind), left, right)
                for index, count in enumerate(counts):
                    shift = count % width
                    assert left[index].item() == ((word << shift) | (word >> (width - shift))) & mask
                    assert right[index].item() == ((word >> shift) | (word << (width - shift))) & mask


@kernel
def fmix_each(x, out) -> None:
    for i in items(x):
        out[i] = fmix(x[i])


@kernel
def fnv1a_each(x, out) -> None:
    for i in items(x):
        out[i] = fnv1a(x[i])


@kernel
def crc_span(data: Vector[T.u8], out, polynomial, start=0, trim=0) -> None:
    for _ in items(1):
        out[0] = crc(data, start, data.shape[0] - trim, polynomial)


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
        with device:
            out = np.zeros_like(x32)
            fmix_each(x32, out)
            assert np.array_equal(out, want32), ("fmix32", device)
            out = np.zeros_like(x64)
            fmix_each(x64, out)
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
        with device:
            out = np.zeros_like(x32)
            fnv1a_each(x32, out)
            assert np.array_equal(out, want32), ("fnv1a32", device)
            out = np.zeros_like(x64)
            fnv1a_each(x64, out)
            assert np.array_equal(out, want64), ("fnv1a64", device)


def test_crc32_matches_zlib_and_the_check_value_on_every_device() -> None:
    check = np.frombuffer(b"123456789", np.uint8).copy()
    rng = np.random.default_rng(703)
    data = rng.integers(0, 256, 5000, dtype=np.uint8)
    for device in krn.devices():
        with device:
            out = np.zeros(1, np.uint32)
            crc_span(check, out, np.uint32(IEEE))
            assert int(out[0]) == 0xCBF43926, ("crc32 check value", device)
            crc_span(data, out, np.uint32(IEEE))
            assert int(out[0]) == zlib.crc32(data.tobytes()), ("crc32 whole", device)
            crc_span(data, out, np.uint32(IEEE), 3, 2)
            assert int(out[0]) == zlib.crc32(data[3:-2].tobytes()), ("crc32 inner", device)


def test_crc32c_matches_the_check_value_and_the_iscsi_vectors_on_every_device() -> None:
    """The CRC catalogue's check value and the four 32-byte vectors of RFC 3720, appendix B.4."""
    vectors = {
        b"123456789": 0xE3069283,
        bytes(32): 0x8A9136AA,
        b"\xff" * 32: 0x62A8AB43,
        bytes(range(32)): 0x46DD794E,
        bytes(range(31, -1, -1)): 0x113FDB5C,
    }
    for device in krn.devices():
        with device:
            for data, want in vectors.items():
                out = np.zeros(1, np.uint32)
                crc_span(np.frombuffer(data, np.uint8).copy(), out, np.uint32(CASTAGNOLI))
                assert int(out[0]) == want, ("crc32c", data[:9], device)


def test_crc64_matches_the_xz_check_value_on_every_device() -> None:
    """The CRC catalogue's check value of CRC-64/XZ, and the empty input."""
    for device in krn.devices():
        with device:
            for data, want in ((b"123456789", 0x995DC9BBDF1939FA), (b"", 0)):
                out = np.zeros(1, np.uint64)
                crc_span(np.frombuffer(data, np.uint8).copy(), out, np.uint64(XZ))
                assert int(out[0]) == want, ("crc64", data, device)
