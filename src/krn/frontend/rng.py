"""Counter-based random numbers: Philox-4x32-10 of Random123, one 32-bit word per call.

`rng.philox4x32(c0, c1, c2, c3, k0, k1, word)` returns word `word` (0 to 3) of the block that the counter words (c0 the
least significant) and the key words (k0 the least significant) name. Every operand is a u32 scalar, or a tile of u32
for a draw per lane, and the result has the same shape. A block depends only on its arguments, so the stream is
reproducible and any counter can be drawn out of order. The published known-answer vectors of Random123 pin it.

`rng.dropout(x, counter, seed, keep_below, keep)` drops the elements of a float scalar or tile by that stream: each
element's mask is word 0 of its own counter under `seed`, so the mask does not depend on the order or the device that
draws it. `rng.keep_threshold(p)` gives `keep_below` for a drop probability p.
"""

from typing import overload

from krn._internals.operation import operation, refuse
from krn.compiler.dtypes import INTEGERS, U32
from krn.facts.targets import Target
from krn.frontend.tile import Rank, Tile
from krn.types import f32, f64, u32, u64

from ..types.numbers.floating import fp


@overload
def philox4x32(c0: u32, c1: u32, c2: u32, c3: u32, k0: u32, k1: u32, word: int = 0) -> u32: ...


@overload
def philox4x32(
    c0: u32 | Tile[u32],
    c1: u32 | Tile[u32],
    c2: u32 | Tile[u32],
    c3: u32 | Tile[u32],
    k0: u32 | Tile[u32],
    k1: u32 | Tile[u32],
    word: int = 0,
) -> Tile[u32]: ...


@operation
def philox4x32(
    c0: u32 | Tile[u32],
    c1: u32 | Tile[u32],
    c2: u32 | Tile[u32],
    c3: u32 | Tile[u32],
    k0: u32 | Tile[u32],
    k1: u32 | Tile[u32],
    word: int = 0,
) -> u32 | Tile[u32]:
    """Word `word` of the Philox-4x32-10 block of the counter (c0..c3) and the key (k0, k1); `word` is 0 to 3.

    Each round multiplies c0 and c2 by the two multipliers as 64-bit products, mixes the high words with c1, c3 and the
    key and keeps the low words, then the key steps by the two constants. Ten rounds, as Random123 specifies. The rounds
    are written out, since a loop does not carry the counter from one round to the next in an operation body.
    """
    # round 1
    p0 = u64(0xD2511F53) * c0.to(u64)
    p1 = u64(0xCD9E8D57) * c2.to(u64)
    n0 = (p1 >> 32).to(u32) ^ c1 ^ k0
    n2 = (p0 >> 32).to(u32) ^ c3 ^ k1
    c1, c3 = p1.to(u32), p0.to(u32)
    c0, c2 = n0, n2
    k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    # round 2
    p0 = u64(0xD2511F53) * c0.to(u64)
    p1 = u64(0xCD9E8D57) * c2.to(u64)
    n0 = (p1 >> 32).to(u32) ^ c1 ^ k0
    n2 = (p0 >> 32).to(u32) ^ c3 ^ k1
    c1, c3 = p1.to(u32), p0.to(u32)
    c0, c2 = n0, n2
    k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    # round 3
    p0 = u64(0xD2511F53) * c0.to(u64)
    p1 = u64(0xCD9E8D57) * c2.to(u64)
    n0 = (p1 >> 32).to(u32) ^ c1 ^ k0
    n2 = (p0 >> 32).to(u32) ^ c3 ^ k1
    c1, c3 = p1.to(u32), p0.to(u32)
    c0, c2 = n0, n2
    k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    # round 4
    p0 = u64(0xD2511F53) * c0.to(u64)
    p1 = u64(0xCD9E8D57) * c2.to(u64)
    n0 = (p1 >> 32).to(u32) ^ c1 ^ k0
    n2 = (p0 >> 32).to(u32) ^ c3 ^ k1
    c1, c3 = p1.to(u32), p0.to(u32)
    c0, c2 = n0, n2
    k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    # round 5
    p0 = u64(0xD2511F53) * c0.to(u64)
    p1 = u64(0xCD9E8D57) * c2.to(u64)
    n0 = (p1 >> 32).to(u32) ^ c1 ^ k0
    n2 = (p0 >> 32).to(u32) ^ c3 ^ k1
    c1, c3 = p1.to(u32), p0.to(u32)
    c0, c2 = n0, n2
    k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    # round 6
    p0 = u64(0xD2511F53) * c0.to(u64)
    p1 = u64(0xCD9E8D57) * c2.to(u64)
    n0 = (p1 >> 32).to(u32) ^ c1 ^ k0
    n2 = (p0 >> 32).to(u32) ^ c3 ^ k1
    c1, c3 = p1.to(u32), p0.to(u32)
    c0, c2 = n0, n2
    k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    # round 7
    p0 = u64(0xD2511F53) * c0.to(u64)
    p1 = u64(0xCD9E8D57) * c2.to(u64)
    n0 = (p1 >> 32).to(u32) ^ c1 ^ k0
    n2 = (p0 >> 32).to(u32) ^ c3 ^ k1
    c1, c3 = p1.to(u32), p0.to(u32)
    c0, c2 = n0, n2
    k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    # round 8
    p0 = u64(0xD2511F53) * c0.to(u64)
    p1 = u64(0xCD9E8D57) * c2.to(u64)
    n0 = (p1 >> 32).to(u32) ^ c1 ^ k0
    n2 = (p0 >> 32).to(u32) ^ c3 ^ k1
    c1, c3 = p1.to(u32), p0.to(u32)
    c0, c2 = n0, n2
    k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    # round 9
    p0 = u64(0xD2511F53) * c0.to(u64)
    p1 = u64(0xCD9E8D57) * c2.to(u64)
    n0 = (p1 >> 32).to(u32) ^ c1 ^ k0
    n2 = (p0 >> 32).to(u32) ^ c3 ^ k1
    c1, c3 = p1.to(u32), p0.to(u32)
    c0, c2 = n0, n2
    k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    # round 10
    p0 = u64(0xD2511F53) * c0.to(u64)
    p1 = u64(0xCD9E8D57) * c2.to(u64)
    n0 = (p1 >> 32).to(u32) ^ c1 ^ k0
    n2 = (p0 >> 32).to(u32) ^ c3 ^ k1
    c1, c3 = p1.to(u32), p0.to(u32)
    c0, c2 = n0, n2
    return c0 if word == 0 else c1 if word == 1 else c2 if word == 2 else c3


refuse(
    philox4x32,
    Target,
    operands=frozenset(INTEGERS - {U32}),
    reason="philox4x32 works on u32 words: its multiplies are 32-bit, so another width gives other bits",
    instead="convert the counter and key words to u32 with .to(T.u32), then call philox4x32",
)


def keep_threshold(p: float) -> int:
    """The `keep_below` of `dropout` for drop probability `p` in (0, 1): round((1 - p) * 2**32)."""
    return round((1 - p) * 2**32)


@overload
def dropout[F: fp](x: F, counter: u32, seed: u32, keep_below: u32, keep: F) -> F: ...


@overload
def dropout[F: fp, D: Rank](
    x: Tile[F, D], counter: Tile[u32, D], seed: u32, keep_below: u32, keep: F
) -> Tile[F, D]: ...


@operation
def dropout[F: fp](x: F | Tile[F], counter: u32 | Tile[u32], seed: u32, keep_below: u32, keep: F) -> F | Tile[F]:
    """Dropout of `x` by the stream of `counter` under `seed`: an element is kept when word 0 of its counter is below
    `keep_below`, and a kept element is divided by `keep`. A dropped element is zero.

    The caller sets both from the drop probability p: `keep_below` is `keep_threshold(p)` and `keep` is `1 - p`, in the
    element's float type. They are runtime values, so one compiled kernel serves every p.
    """
    zero = counter - counter
    word = philox4x32(counter, zero, zero, zero, seed, zero, 0)
    kept = word < keep_below
    return x / keep if kept else keep.dtype(0.0)


@operation
def _threefry_mix(x0: u64, x1: u64, rotation: int) -> tuple[u64, u64]:
    """One Threefry-2x64 round: the words add, the second rotates left by `rotation`, then the sum is xored into it."""
    x0 = x0 + x1
    x1 = (x1 << rotation) | (x1 >> (64 - rotation))
    return x0, x1 ^ x0


@operation
def threefry2x64_20(c0: u64, c1: u64, k0: u64, k1: u64, word: int = 0) -> u64:
    """Word `word` (0 or 1) of Threefry-2x64-20 of the counter (c0, c1) under the key (k0, k1), as Random123 defines
    it: twenty rounds with the rotations 16, 42, 12, 31, 16, 32, 24, 21, and the key injected before the first round and
    after every fourth round, with the key schedule (k0, k1, k0 ^ k1 ^ 0x1BD11BDAA9FC1A22)."""
    k2 = k0 ^ k1 ^ 0x1BD11BDAA9FC1A22
    x0, x1 = c0 + k0, c1 + k1
    x0, x1 = _threefry_mix(x0, x1, 16)
    x0, x1 = _threefry_mix(x0, x1, 42)
    x0, x1 = _threefry_mix(x0, x1, 12)
    x0, x1 = _threefry_mix(x0, x1, 31)
    x0, x1 = x0 + k1, x1 + k2 + 1
    x0, x1 = _threefry_mix(x0, x1, 16)
    x0, x1 = _threefry_mix(x0, x1, 32)
    x0, x1 = _threefry_mix(x0, x1, 24)
    x0, x1 = _threefry_mix(x0, x1, 21)
    x0, x1 = x0 + k2, x1 + k0 + 2
    x0, x1 = _threefry_mix(x0, x1, 16)
    x0, x1 = _threefry_mix(x0, x1, 42)
    x0, x1 = _threefry_mix(x0, x1, 12)
    x0, x1 = _threefry_mix(x0, x1, 31)
    x0, x1 = x0 + k0, x1 + k1 + 3
    x0, x1 = _threefry_mix(x0, x1, 16)
    x0, x1 = _threefry_mix(x0, x1, 32)
    x0, x1 = _threefry_mix(x0, x1, 24)
    x0, x1 = _threefry_mix(x0, x1, 21)
    x0, x1 = x0 + k1, x1 + k2 + 4
    x0, x1 = _threefry_mix(x0, x1, 16)
    x0, x1 = _threefry_mix(x0, x1, 42)
    x0, x1 = _threefry_mix(x0, x1, 12)
    x0, x1 = _threefry_mix(x0, x1, 31)
    x0, x1 = x0 + k2, x1 + k0 + 5
    return x0 if word == 0 else x1


@operation
def pcg32(state: u64, inc: u64) -> tuple[u64, u32]:
    """One step of PCG-XSH-RR 64/32 (O'Neill): the next state, and the 32-bit output of the old state. A stream starts
    from state 0 with inc = (sequence << 1) | 1, a first step, state += seed, and a second step."""
    xorshifted = u32(((state >> 18) ^ state) >> 27)
    rotation = u32(state >> 59)
    return state * 6364136223846793005 + inc, (xorshifted >> rotation) | (xorshifted << ((0 - rotation) & 31))


@operation
def squares32(counter: u64, key: u64) -> u32:
    """Squares32 of Widynski (2020): four rounds of square, add and a swap of the 32-bit halves; the high word is the
    result."""
    x = counter * key
    y = x
    z = y + key
    x = x * x + y
    x = (x >> 32) | (x << 32)
    x = x * x + z
    x = (x >> 32) | (x << 32)
    x = x * x + y
    x = (x >> 32) | (x << 32)
    return u32((x * x + z) >> 32)


@operation
def uniform_f32(bits: u32) -> f32:
    """A float32 uniform in [0, 1) from the top 24 bits of a 32-bit word: every value is a multiple of 2**-24."""
    return (bits >> 8).to(f32) * 5.9604644775390625e-08


@operation
def uniform_f64(bits: u64) -> f64:
    """A float64 uniform in [0, 1) from the top 53 bits of a 64-bit word: every value is a multiple of 2**-53."""
    return (bits >> 11).to(f64) * 1.1102230246251565e-16


@operation
def fastrange(x: u32, n: u32) -> u32:
    """A value in [0, n) from a 32-bit word x: the high half of x * n (Lemire's fastrange), with no division."""
    return ((x.to(u64) * n.to(u64)) >> 32).to(u32)
