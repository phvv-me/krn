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
        where(
            k == 0,
            r0,
            where(
                k == 1,
                r1,
                where(k == 2, r2, where(k == 3, r3, where(k == 4, r4, where(k == 5, r5, where(k == 6, r6, 0))))),
            ),
        ),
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
    y = where(x >> 16 == 0, x << 16, x)
    n = where(x >> 16 == 0, u32(16), u32(0))
    n = n + where(y >> 24 == 0, u32(8), u32(0))
    y = where(y >> 24 == 0, y << 8, y)
    n = n + where(y >> 28 == 0, u32(4), u32(0))
    y = where(y >> 28 == 0, y << 4, y)
    n = n + where(y >> 30 == 0, u32(2), u32(0))
    y = where(y >> 30 == 0, y << 2, y)
    return n + where(y >> 31 == 0, u32(1), u32(0))


@kernel
def _reduce[F: fp](ax: F) -> tuple[u32, F, F]:
    """The quadrant n mod 4 and the remainder r = rhi + rlo of ax >= 2**13, with ax = n*pi/2 + r and |r| <= pi/4."""
    y = ax
    big = y >= f32(1.8446744073709552e19)
    big_e = where(big, i32(64), i32(0))
    y = where(big, y * 5.421010862427522e-20, y)
    big = y >= f32(4294967296.0)
    big_e = big_e + where(big, i32(32), i32(0))
    y = where(big, y * 2.3283064365386963e-10, y)
    big = y >= f32(65536.0)
    big_e = big_e + where(big, i32(16), i32(0))
    y = where(big, y * 1.52587890625e-05, y)
    big = y >= f32(256.0)
    big_e = big_e + where(big, i32(8), i32(0))
    y = where(big, y * 0.00390625, y)
    big = y >= f32(16.0)
    big_e = big_e + where(big, i32(4), i32(0))
    y = where(big, y * 0.0625, y)
    big = y >= f32(4.0)
    big_e = big_e + where(big, i32(2), i32(0))
    y = where(big, y * 0.25, y)
    big = y >= f32(2.0)
    big_e = big_e + where(big, i32(1), i32(0))
    y = where(big, y * 0.5, y)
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
    inv = where(rnd == 1, u32(0xFFFFFFFF), u32(0))
    w0 = _window(s - 32, r0, r1, r2, r3, r4, r5, r6) ^ inv
    w1 = _window(s - 64, r0, r1, r2, r3, r4, r5, r6) ^ inv
    w2 = _window(s - 96, r0, r1, r2, r3, r4, r5, r6) ^ inv
    w3 = _window(s - 128, r0, r1, r2, r3, r4, r5, r6) ^ inv
    first = w0 != 0
    lsh = where(first, _clz32(w0), _clz32(w1))
    lz = where(first, lsh, 32 + lsh)
    a = where(first, w0, w1)
    b = where(first, w1, w2)
    c = where(first, w2, w3)
    upper = where(lsh == 0, a, (a << lsh) | (b >> (32 - lsh)))
    nxt = where(lsh == 0, b, (b << lsh) | (c >> (32 - lsh)))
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
    return (n_int + rnd) & 3, where(flip, -value_hi, value_hi), where(flip, -value_lo, value_lo)
