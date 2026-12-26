from .._internals.operation import operation
from ..frontend.bits import rotl, rotr
from ..math.core.functions import umul64hi
from ..types import u32, u64

PCG_MULTIPLIER = 6364136223846793005


@operation
def xoshiro256starstar(s0: u64, s1: u64, s2: u64, s3: u64) -> tuple[u64, u64, u64, u64, u64]:
    """Four next-state words and one output of xoshiro256** 1.0. Supply a nonzero 256-bit state."""
    word = rotl(s1 * 5, 7) * 9
    shifted = s1 << 17
    s2, s3 = s2 ^ s0, s3 ^ s1
    return s0 ^ s3, s1 ^ s2, s2 ^ shifted, rotl(s3, 45), word


@operation
def xoroshiro128plusplus(s0: u64, s1: u64) -> tuple[u64, u64, u64]:
    """Two next-state words and one output of xoroshiro128++ 1.0. Supply a nonzero 128-bit state."""
    word = rotl(s0 + s1, 17) + s0
    mixed = s0 ^ s1
    return rotl(s0, 49) ^ mixed ^ (mixed << 21), rotl(mixed, 28), word


@operation
def wyrand(state: u64) -> tuple[u64, u64]:
    """Next state and output of wyrand from wyhash final4.3, with its default 128-bit product mix."""
    state = state + 0x2D358DCCAA6C78A5
    other = state ^ 0x8BB84B93962EACC9
    return state, (state * other) ^ umul64hi(state, other)


@operation
def pcg32(state: u64, inc: u64) -> tuple[u64, u32]:
    """One step of PCG-XSH-RR 64/32 (O'Neill): the next state, and the 32-bit output of the old state. A stream starts
    from state 0 with inc = (sequence << 1) | 1, a first step, state += seed, and a second step."""
    return state * PCG_MULTIPLIER + inc, rotr(u32(((state >> 18) ^ state) >> 27), u32(state >> 59))
