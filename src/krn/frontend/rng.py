from typing import overload

from .._internals.operation import operation, refuse
from ..compiler.dtypes import INTEGERS, U32
from ..facts.targets import Target
from ..math.core.checked_cast import checked_cast
from ..math.core.log import log
from ..math.core.sincospi import sincospi
from ..math.core.sqrt import sqrt
from ..math.core.umulhi import umulhi
from ..types import Integer, f32, f64, i32, u1, u32, u64
from ..types.numbers.floating import fp
from .bits import rotl
from .tile import Rank, Tile

GOLDEN32 = 0x9E3779B9  # 2**32 over the golden ratio, Philox's first key step
PHILOX_M0 = 0xD2511F53  # Philox-4x32's first multiplier
PHILOX_M1 = 0xCD9E8D57  # Philox-4x32's second multiplier
PHILOX_STEP = 0xBB67AE85  # Philox's second key step, 2**32 times sqrt(3) - 1
THREEFRY_PARITY = 0x1BD11BDAA9FC1A22
THREEFRY_ROTATIONS = (16, 42, 12, 31, 16, 32, 24, 21)  # Threefry-2x64, the first four for odd groups
THREEFRY4_LEFT = (14, 52, 23, 5, 25, 46, 58, 32)
THREEFRY4_RIGHT = (16, 57, 40, 37, 33, 12, 22, 32)


@overload
def philox4x32(c0: u32, c1: u32, c2: u32, c3: u32, k0: u32, k1: u32, word: i32 | int = 0) -> u32: ...


@overload
def philox4x32(
    c0: u32 | Tile[u32],
    c1: u32 | Tile[u32],
    c2: u32 | Tile[u32],
    c3: u32 | Tile[u32],
    k0: u32 | Tile[u32],
    k1: u32 | Tile[u32],
    word: i32 | int = 0,
) -> Tile[u32]: ...


@operation
def philox4x32(
    c0: u32 | Tile[u32],
    c1: u32 | Tile[u32],
    c2: u32 | Tile[u32],
    c3: u32 | Tile[u32],
    k0: u32 | Tile[u32],
    k1: u32 | Tile[u32],
    word: i32 | int = 0,
) -> u32 | Tile[u32]:
    """Word `word` of the Philox-4x32-10 block of the counter (c0..c3) and the key (k0, k1); `word` is 0 to 3.

    Ten rounds, the key stepped by the golden ratio and by sqrt(3) - 1 between them."""
    if word < 0 or word > 3:
        raise IndexError("Philox word must be in [0, 3]")
    c0, c1, c2, c3 = philox4x32_block(c0, c1, c2, c3, k0, k1)
    return c0 if word == 0 else c1 if word == 1 else c2 if word == 2 else c3


@overload
def philox4x32_block(c0: u32, c1: u32, c2: u32, c3: u32, k0: u32, k1: u32) -> tuple[u32, u32, u32, u32]: ...


@overload
def philox4x32_block(
    c0: u32 | Tile[u32],
    c1: u32 | Tile[u32],
    c2: u32 | Tile[u32],
    c3: u32 | Tile[u32],
    k0: u32 | Tile[u32],
    k1: u32 | Tile[u32],
) -> tuple[Tile[u32], Tile[u32], Tile[u32], Tile[u32]]: ...


@operation
def philox4x32_block(c0, c1, c2, c3, k0, k1):
    """All four Philox-4x32-10 output words of a counter under one key, in Random123 order."""
    c0, c1, c2, c3 = _philox_round((c0, c1, c2, c3), (k0, k1))
    for _ in range(9):
        k0, k1 = k0 + GOLDEN32, k1 + PHILOX_STEP
        c0, c1, c2, c3 = _philox_round((c0, c1, c2, c3), (k0, k1))
    return c0, c1, c2, c3


@operation
def _philox_round(counter, key):
    c0, c1, c2, c3 = counter
    k0, k1 = key
    return umulhi(c2, u32(PHILOX_M1)) ^ c1 ^ k0, c2 * PHILOX_M1, umulhi(c0, u32(PHILOX_M0)) ^ c3 ^ k1, c0 * PHILOX_M0


for _generator in (philox4x32, philox4x32_block):
    refuse(
        _generator,
        Target,
        operands=frozenset(INTEGERS - {U32}),
        reason=f"{_generator.__name__} works on u32 words because Philox-4x32 specifies 32-bit products",
        instead="convert the counter and key words to u32 with .to(T.u32)",
    )


@overload
def dropout[F: fp](x: F, counter: u32, seed: u32, keep_below: u32, keep: F) -> F: ...


@overload
def dropout[F: fp, D: Rank](
    x: Tile[F, D], counter: Tile[u32, D], seed: u32, keep_below: u32, keep: F
) -> Tile[F, D]: ...


@operation
def dropout[F: fp](x: F | Tile[F], counter: u32 | Tile[u32], seed: u32, keep_below: u32, keep: F) -> F | Tile[F]:
    """Dropout of `x` by the stream of `counter` under `seed`: an element is kept when word 0 of its counter is below
    `keep_below`, and a kept element is divided by `keep`. A dropped element is zero."""
    zero = counter - counter
    word = philox4x32(counter, zero, zero, zero, seed, zero, 0)
    kept = word < keep_below
    return x / keep if kept else keep.dtype(0.0)


@operation
def _threefry_mix(x0: u64, x1: u64, rotation: int) -> tuple[u64, u64]:
    """Mix one pair of 64-bit Threefry words."""
    x0 = x0 + x1
    return x0, rotl(x1, rotation) ^ x0


@operation
def threefry2x64_20(c0: u64, c1: u64, k0: u64, k1: u64, word: i32 | int = 0) -> u64:
    """Word `word` (0 or 1) of Threefry-2x64-20 of the counter (c0, c1) under the key (k0, k1), as Random123 defines it.

    Twenty rounds take the rotations of THREEFRY_ROTATIONS, four at a time, and the key schedule (k0, k1, k0 ^ k1 ^
    THREEFRY_PARITY) is injected before the first round and after every fourth, with the injection's count."""
    if word < 0 or word > 1:
        raise IndexError("Threefry word must be in [0, 1]")
    keys = (k0, k1, k0 ^ k1 ^ THREEFRY_PARITY)
    x0, x1 = c0 + k0, c1 + k1
    for injection in range(1, 6):
        for rotation in THREEFRY_ROTATIONS[(injection - 1) % 2 * 4 : (injection - 1) % 2 * 4 + 4]:
            x0, x1 = _threefry_mix(x0, x1, rotation)
        x0, x1 = x0 + keys[injection % 3], x1 + keys[(injection + 1) % 3] + injection
    return x0 if word == 0 else x1


@operation
def threefry4x64_20(
    c0: u64, c1: u64, c2: u64, c3: u64, k0: u64, k1: u64, k2: u64, k3: u64
) -> tuple[u64, u64, u64, u64]:
    """The four words of Random123 Threefry-4x64-20, in counter order."""
    keys = (k0, k1, k2, k3, k0 ^ k1 ^ k2 ^ k3 ^ THREEFRY_PARITY)
    x0, x1, x2, x3 = c0 + k0, c1 + k1, c2 + k2, c3 + k3
    for injection in range(1, 6):
        for i in range(((injection - 1) % 2) * 4, ((injection - 1) % 2) * 4 + 4):
            x0, x1 = _threefry_mix(x0, x1, THREEFRY4_LEFT[i])
            x2, x3 = _threefry_mix(x2, x3, THREEFRY4_RIGHT[i])
            x1, x3 = x3, x1
        x0, x1 = x0 + keys[injection % 5], x1 + keys[(injection + 1) % 5]
        x2, x3 = x2 + keys[(injection + 2) % 5], x3 + keys[(injection + 3) % 5] + injection
    return x0, x1, x2, x3


@operation
def squares32(counter: u64, key: u64) -> u32:
    """Squares32 of Widynski (2020): four rounds of square, add and a swap of the 32-bit halves; the high word is the
    result."""
    x = counter * key
    y = x
    z = y + key
    x = rotl(x * x + y, 32)
    x = rotl(x * x + z, 32)
    x = rotl(x * x + y, 32)
    return u32((x * x + z) >> 32)


@operation
def uniform_f32(bits: u32) -> f32:
    """A float32 uniform in [0, 1) from the top 24 bits of a 32-bit word: every value is a multiple of 2**-24."""
    return (bits >> 8).to(f32) * 5.9604644775390625e-08


@operation
def _block_at[I: Integer](index: I, key: u64, stream: u64) -> tuple[u32, u32, u32, u32]:
    block = checked_cast(index, to=u64) >> 2
    return philox4x32_block(
        block.to(u32), (block >> 32).to(u32), stream.to(u32), (stream >> 32).to(u32), key.to(u32), (key >> 32).to(u32)
    )


@operation
def _word_at[I: Integer](index: I, key: u64, stream: u64) -> u32:
    a, b, c, d = _block_at(index, key, stream)
    lane = index & 3
    return a if lane == 0 else b if lane == 1 else c if lane == 2 else d


@operation
def uniform_at[I: Integer](index: I, key: u64, stream: u64 | int = 0) -> f32:
    """Standard uniform sample at a logical element of a Philox stream."""
    return uniform_f32(_word_at(index, key, u64(stream)))


@operation
def bernoulli_at[I: Integer](index: I, key: u64, threshold: u64, stream: u64 | int = 0) -> u1:
    """Compare a full Philox word with a threshold in [0, 2**32], inclusive."""
    return u1(u64(_word_at(index, key, u64(stream))) < threshold)


@operation
def normal_at[I: Integer](index: I, key: u64, stream: u64 | int = 0) -> f32:
    """Standard normal for a logical index. Each adjacent pair shares two words of a Philox block."""
    a, b, c, d = _block_at(index, key, u64(stream))
    first = a if (index & 2) == 0 else c
    second = b if (index & 2) == 0 else d
    radius = sqrt(-2.0 * log(1.0 - uniform_f32(first)))
    sine, cosine = sincospi(2.0 * uniform_f32(second))
    return radius * (cosine if (index & 1) == 0 else sine)


@operation
def uniform_f64(bits: u64) -> f64:
    """A float64 uniform in [0, 1) from the top 53 bits of a 64-bit word: every value is a multiple of 2**-53."""
    return (bits >> 11).to(f64) * 1.1102230246251565e-16


@operation
def fastrange(x: u32, n: u32) -> u32:
    """A value in [0, n) from a 32-bit word x: the high half of x * n (Lemire's fastrange), with no division."""
    return umulhi(x, n)
