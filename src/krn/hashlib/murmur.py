from ..frontend.bits import rotl
from ..frontend.kernel import kernel
from ..frontend.memory import Vector
from ..types import u8, u32, u64
from .parts import load, mix, prefix


@kernel
def fmix[U: (u32, u64)](x: U) -> U:
    """MurmurHash3's finalizer at the width of `x`, 32 or 64 bits.

    It is a bijection on the words of that width and maps zero to zero."""
    if x.dtype.bits == 64:
        return mix(x, (33, 33, 33), (0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53))
    return mix(x, (16, 13, 16), (0x85EBCA6B, 0xC2B2AE35))


@kernel
def _scrambled(k: u32) -> u32:
    return rotl(k * 0xCC9E2D51, 15) * 0x1B873593


@kernel
def _block(h: u32, k: u32) -> u32:
    return rotl(h ^ _scrambled(k), 13) * 5 + 0xE6546B64


@kernel
def murmur3(x: u32, seed: u32) -> u32:
    """MurmurHash3 x86_32 of one four-byte key."""
    return fmix(_block(seed, x) ^ 4)


@kernel
def murmur3_bytes(data: Vector[u8], start: u32, stop: u32, seed: u32) -> u32:
    """MurmurHash3 x86_32 of data[start:stop], without alignment requirements or allocation."""
    cursor = start
    state = seed
    for _ in range((stop - start) // 4):
        state = _block(state, load(data, cursor, u32))
        cursor += 4
    if stop > cursor:
        state = state ^ _scrambled(prefix(data, cursor, u32, stop - cursor))
    return fmix(state ^ u32(stop - start))
