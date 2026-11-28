from ...frontend.kernel import kernel
from ...types import f32, i32, u32
from ...types.numbers.floating import fp
from ...types.numbers.integer import u64
from ._pow2 import _pow2
from ._two_prod import _two_prod
from .where import where


@kernel
def _word(k, r0, r1, r2, r3, r4, r5, r6):
    """Word k of the product Q, least significant first (k < 0 and k > 6 read as zero)."""
    return where(
        k < 0,
        0,
        r0
        if k == 0
        else r1
        if k == 1
        else r2
        if k == 2
        else r3
        if k == 3
        else r4
        if k == 4
        else r5
        if k == 5
        else where(k == 6, r6, 0),
    )


@kernel
def _window(p, r0, r1, r2, r3, r4, r5, r6):
    """The 32 bits of Q at positions p .. p+31 (positions below zero read as zero)."""
    w = p >> 5
    o = (p & 31).to(u32)
    lo = _word(w, r0, r1, r2, r3, r4, r5, r6) >> o
    hi = where(o == 0, 0, _word(w + 1, r0, r1, r2, r3, r4, r5, r6) << (32 - o))
    return lo | hi


@kernel
def _clz32(x):
    """The number of leading zero bits of a 32-bit word, by halving the shift (the reduction never reads zero)."""
    y = x << 16 if x >> 16 == 0 else x
    n = u32(16) if x >> 16 == 0 else u32(0)
    n = n + (u32(8) if y >> 24 == 0 else u32(0))
    y = y << 8 if y >> 24 == 0 else y
    n = n + (u32(4) if y >> 28 == 0 else u32(0))
    y = y << 4 if y >> 28 == 0 else y
    n = n + (u32(2) if y >> 30 == 0 else u32(0))
    y = y << 2 if y >> 30 == 0 else y
    return n + (u32(1) if y >> 31 == 0 else u32(0))


@kernel
def _reduce[F: fp](ax: F) -> tuple[u32, F, F]:
    """The quadrant n mod 4 and the remainder r = rhi + rlo of ax >= 2**13, with ax = n*pi/2 + r and |r| <= pi/4."""
    y = ax
    big = y >= f32(1.8446744073709552e19)
    big_e = i32(64) if big else i32(0)
    y = y * 5.421010862427522e-20 if big else y
    big = y >= f32(4294967296.0)
    big_e = big_e + (i32(32) if big else i32(0))
    y = y * 2.3283064365386963e-10 if big else y
    big = y >= f32(65536.0)
    big_e = big_e + (i32(16) if big else i32(0))
    y = y * 1.52587890625e-05 if big else y
    big = y >= f32(256.0)
    big_e = big_e + (i32(8) if big else i32(0))
    y = y * 0.00390625 if big else y
    big = y >= f32(16.0)
    big_e = big_e + (i32(4) if big else i32(0))
    y = y * 0.0625 if big else y
    big = y >= f32(4.0)
    big_e = big_e + (i32(2) if big else i32(0))
    y = y * 0.25 if big else y
    big = y >= f32(2.0)
    big_e = big_e + (i32(1) if big else i32(0))
    y = y * 0.5 if big else y
    m = (y * 8388608.0).to(u32)
    mq = m.to(u64)
    p5 = mq * 0x3C439041
    p4 = mq * 0xDB629599
    p3 = mq * 0xF534DDC0
    p2 = mq * 0xFC2757D1
    p1 = mq * 0x4E441529
    p0 = mq * 0xA2F9836E
    r0 = (p5 & 0xFFFFFFFF).to(u32)
    acc = (p5 >> 32) + (p4 & 0xFFFFFFFF)
    r1 = (acc & 0xFFFFFFFF).to(u32)
    acc = (p4 >> 32) + (p3 & 0xFFFFFFFF) + (acc >> 32)
    r2 = (acc & 0xFFFFFFFF).to(u32)
    acc = (p3 >> 32) + (p2 & 0xFFFFFFFF) + (acc >> 32)
    r3 = (acc & 0xFFFFFFFF).to(u32)
    acc = (p2 >> 32) + (p1 & 0xFFFFFFFF) + (acc >> 32)
    r4 = (acc & 0xFFFFFFFF).to(u32)
    acc = (p1 >> 32) + (p0 & 0xFFFFFFFF) + (acc >> 32)
    r5 = (acc & 0xFFFFFFFF).to(u32)
    r6 = ((p0 >> 32) + (acc >> 32)).to(u32)
    s = 215 - big_e
    n_int = _window(s, r0, r1, r2, r3, r4, r5, r6) & 3
    rnd = _window(s - 1, r0, r1, r2, r3, r4, r5, r6) & 1
    inv = u32(0xFFFFFFFF) if rnd == 1 else u32(0)
    w0 = _window(s - 32, r0, r1, r2, r3, r4, r5, r6) ^ inv
    w1 = _window(s - 64, r0, r1, r2, r3, r4, r5, r6) ^ inv
    w2 = _window(s - 96, r0, r1, r2, r3, r4, r5, r6) ^ inv
    w3 = _window(s - 128, r0, r1, r2, r3, r4, r5, r6) ^ inv
    first = w0 != 0
    lsh = _clz32(w0) if first else _clz32(w1)
    lz = lsh if first else 32 + lsh
    a = w0 if first else w1
    b = w1 if first else w2
    c = w2 if first else w3
    upper = a if lsh == 0 else (a << lsh) | (b >> (32 - lsh))
    nxt = b if lsh == 0 else (b << lsh) | (c >> (32 - lsh))
    hi24 = (upper >> 8).to(f32)
    lo24 = (((upper & 255) << 16) | (nxt >> 16)).to(f32)
    bpart = lo24 * 5.960464477539063e-08
    ph, pl = _two_prod(hi24, 1.5707963705062866)
    cross = hi24 * -4.371138828673793e-08 + bpart * 1.5707963705062866
    total = ph + (pl + cross)
    err = (pl + cross) - (total - ph)
    factor = f32(1.0) / _pow2(lz + 24)
    value_hi = total * factor
    value_lo = err * factor
    flip = rnd == 1
    return (n_int + rnd) & 3, -value_hi if flip else value_hi, -value_lo if flip else value_lo
