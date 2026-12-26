from typing import overload

from ..frontend.bits import rotl
from ..frontend.kernel import kernel
from ..frontend.memory import Vector
from ..types import u8, u32, u64, uint
from ..types.numbers.integer import Idx, Integer
from .parts import load, mix

PRIME32_1 = 0x9E3779B1
PRIME32_2 = 0x85EBCA77
PRIME32_3 = 0xC2B2AE3D
PRIME32_4 = 0x27D4EB2F
PRIME32_5 = 0x165667B1
PRIME64_1 = 0x9E3779B185EBCA87
PRIME64_2 = 0xC2B2AE3D27D4EB4F
PRIME64_3 = 0x165667B19E3779F9
PRIME64_4 = 0x85EBCA77C2B2AE63
PRIME64_5 = 0x27D4EB2F165667C5


@kernel
def _round[U: uint](acc: U | int, lane: U, first: int, second: int, rotation: int) -> U:
    return rotl(acc + lane * second, rotation) * first


@kernel
def _merged64[U: uint](state: U, lane: U) -> U:
    """XXH64's merge of a lane into the state, over the word type, so the kernel of both widths names it."""
    return (state ^ _round(0, lane, PRIME64_1, PRIME64_2, 31)) * PRIME64_1 + PRIME64_4


@kernel
def _lanes[U: uint, I: Integer](data: Vector[u8], start: I, stop: I, seed: U) -> U:
    """The four lanes over the whole stripes of data[start:stop], converged into one state.

    The seed's width picks XXH32 or XXH64: their primes, their round's rotation, and XXH64's merge of each lane.
    """
    wide = seed.dtype.bits == 64
    first, second, rotation = (PRIME64_1, PRIME64_2, 31) if wide else (PRIME32_1, PRIME32_2, 13)
    width = seed.dtype.bits // 8
    lane1, lane2, lane3, lane4 = seed + first + second, seed + second, seed, seed - first
    cursor = start
    for _ in range((stop - start) // (4 * width)):
        lane1 = _round(lane1, load(data, cursor, seed.dtype), first, second, rotation)
        lane2 = _round(lane2, load(data, cursor + width, seed.dtype), first, second, rotation)
        lane3 = _round(lane3, load(data, cursor + 2 * width, seed.dtype), first, second, rotation)
        lane4 = _round(lane4, load(data, cursor + 3 * width, seed.dtype), first, second, rotation)
        cursor += 4 * width
    state = rotl(lane1, 1) + rotl(lane2, 7) + rotl(lane3, 12) + rotl(lane4, 18)
    if wide:
        state = _merged64(_merged64(_merged64(_merged64(state, lane1), lane2), lane3), lane4)
    return state


@kernel
def _avalanche32(state: u32) -> u32:
    return mix(state, (15, 13, 16), (PRIME32_2, PRIME32_3))


@kernel
def _avalanche64(state: u64) -> u64:
    return mix(state, (33, 29, 32), (PRIME64_2, PRIME64_3))


@kernel
def _word32(state: u32, word: u32) -> u32:
    return rotl(state + word * PRIME32_3, 17) * PRIME32_4


@kernel
def _word64(state: u64, word: u64) -> u64:
    return rotl(state ^ _round(0, word, PRIME64_1, PRIME64_2, 31), 27) * PRIME64_1 + PRIME64_4


@kernel
def _tail32[I: Integer](data: Vector[u8], cursor: I, stop: I, state: u32) -> u32:
    for _ in range((stop - cursor) // 4):
        state = _word32(state, load(data, cursor, u32))
        cursor += 4
    while cursor < stop:
        state = rotl(state + data[cursor] * PRIME32_5, 11) * PRIME32_1
        cursor += 1
    return _avalanche32(state)


@kernel
def _tail64[I: Integer](data: Vector[u8], cursor: I, stop: I, state: u64) -> u64:
    for _ in range((stop - cursor) // 8):
        state = _word64(state, load(data, cursor, u64))
        cursor += 8
    if stop - cursor >= 4:
        state = rotl(state ^ (load(data, cursor, u32) * PRIME64_1), 23) * PRIME64_2 + PRIME64_3
        cursor += 4
    while cursor < stop:
        state = rotl(state ^ (data[cursor] * PRIME64_5), 11) * PRIME64_1
        cursor += 1
    return _avalanche64(state)


@overload
def xxh(x: u32, seed: Idx) -> u32: ...
@overload
def xxh(x: u64, seed: Idx) -> u64: ...
@kernel
def xxh[U: (u32, u64), I: Integer](x: U, seed: I | int) -> u32 | u64:
    """XXH32 of a four-byte key `x` and XXH64 of an eight-byte one, the seed taken in the key's type."""
    state = x.dtype(seed)
    if x.dtype.bits == 64:
        return _avalanche64(_word64(state + PRIME64_5 + 8, x))
    return _avalanche32(_word32(state + PRIME32_5 + 4, x))


@overload
def xxh_bytes(data: Vector[u8], start: Idx, stop: Idx, seed: u32) -> u32: ...
@overload
def xxh_bytes(data: Vector[u8], start: Idx, stop: Idx, seed: u64) -> u64: ...
@kernel
def xxh_bytes[U: (u32, u64), I: Integer](data: Vector[u8], start: I, stop: I, seed: U) -> u32 | u64:
    """XXH32 of data[start:stop] for a 32-bit `seed` and XXH64 for a 64-bit one, without alignment requirements or
    allocation."""
    wide = seed.dtype.bits == 64
    stripe = 32 if wide else 16
    state = seed + (PRIME64_5 if wide else PRIME32_5)
    if stop - start >= stripe:
        state = _lanes(data, start, stop, seed)
    cursor = start + (stop - start) // stripe * stripe
    state = state + seed.dtype(stop - start)
    if wide:
        return _tail64(data, cursor, stop, state)
    return _tail32(data, cursor, stop, state)
