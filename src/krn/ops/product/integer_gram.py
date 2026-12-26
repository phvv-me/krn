"""Packed MX operands with integer block dots on ordinary GPU ALUs."""

from ... import Blocks, Kernel, Matrix, T, Tensor, block, cg, kernel, math, shared_array, static_assert
from ...la.sparse import PackedRows, gather_panel
from ..held import private_workspace
from ..launch import Launch
from .gram import _triangle, store_symmetric


@kernel
def _dense[F: T.fp](x: Matrix[F], row: T.i64, first: T.i64) -> T.f32:
    column = first + T.i64(block.thread_rank())
    return x[row, column].to(T.f32) if column < x.shape[1] else T.f32(0)


@kernel
def _sparse[F: T.fp](x: PackedRows[F], row: T.i64, first: T.i64) -> T.f32:
    low, _ = gather_panel(x, row, first, 32, False)
    return low


@kernel
def _code(value: T.f32, exponent: T.i32, four: bool) -> T.i32:
    """Round on the current binade's grid. Carry into the next binade is intentional."""
    bits = math.bitcast(value, T.i32) & 0x7FFFFFFF
    raw = bits >> 23
    if raw == 0:
        lift = math.clz(max(bits, T.i32(1))).to(T.i32) - 8
        mantissa = bits << lift
        field = -126 - lift - exponent
    else:
        mantissa = (bits & 0x7FFFFF) | 0x800000
        field = raw - 127 - exponent
    if four:
        power = max(field, T.i32(0))
        sign = T.i32(8) if math.bitcast(value, T.i32) < 0 else T.i32(0)
        unit = T.i32(1)
        limit = T.i32(7)
    else:
        power = max(field + 6, T.i32(0))
        sign = T.i32(128) if math.bitcast(value, T.i32) < 0 else T.i32(0)
        unit = T.i32(9)
        limit = T.i32(126)
    shift = min(T.i32(25), 23 - field + power - unit)
    whole = mantissa >> shift
    tie = T.i32(1) << (shift - 1)
    rounded = (mantissa + tie - 1 + (whole & 1)) >> shift
    return sign | min(limit, rounded + power * (2 if four else 8))


@kernel
def _offset(group: T.i64 | int, plane: T.i64 | int, planes: int, head_four: bool, tail_four: bool) -> T.i64 | int:
    """Byte offset of a packed plane, one byte per row at each offset."""
    head = 16 if head_four else 32
    tail = 16 if tail_four else 32
    if head_four == tail_four:
        return (group * planes + plane) * head
    return group * (head + (planes - 1) * tail) + (head + (plane - 1) * tail if plane != 0 else 0)


@kernel
def pack_mx[F: T.fp](
    x: PackedRows[F] | Matrix[F],
    codes: Matrix[T.u8],
    scales: Matrix[T.u8],
    masks: Matrix[T.u32] | None,
    load: Kernel[..., T.f32],
    head_four: bool,
    tail_four: bool,
    cover: bool,
    sparse: bool,
    groups: int,
    planes: int,
) -> None:
    """One block per group of 32. A partial last group is zero padded."""
    static_assert(groups > 0, "need at least one MX group")
    index = T.i64(block.index().x)
    row, group = index // groups, index % groups
    lane = block.thread_rank()
    value = load(x, row, group * 32)
    if sparse and masks is not None:
        live = (math.bitcast(value, T.i32) & 0x7FFFFFFF) != 0
        bit = (T.u32(1) << lane) if live else T.u32(0)
        support = cg.this_thread_block().reduce(bit, cg.plus)
        if lane == 0:
            masks[group, row] = support
    peak = shared_array(T.i32, 1)
    invalid = False
    for plane in range(planes):
        slot = group * planes + plane
        four = head_four if head_four == tail_four else (head_four if plane == 0 else tail_four)
        base = _offset(group, plane, planes, head_four, tail_four)
        maximum = cg.this_thread_block().reduce(math.bitcast(value, T.i32) & 0x7FFFFFFF, cg.greater)
        if lane == 0:
            peak[0] = maximum
        block.sync()
        bits = peak[0]
        bad = bits >= 0x7F800000
        invalid = invalid or bad
        top = (bits >> 23) - 127
        if cover and (bits & 0x7FFFFF) > (0x400000 if four else 0x600000):
            top += 1
        exponent = max(T.i32(-127), top - (2 if four else 8)) if bits != 0 else T.i32(0)
        if lane == 0:
            scales[slot, row] = T.u8(255 if invalid else exponent + 127)
        code = _code(T.f32(0) if bad else value, exponent, four)
        if four:
            encoded = shared_array(T.i32, 32)
            encoded[lane] = code
            block.sync()
            if lane % 2 == 0:
                codes[base + T.i64(lane // 2), row] = T.u8(encoded[lane] | (encoded[lane + 1] << 4))
        else:
            codes[base + T.i64(lane), row] = T.u8(code)
        if plane + 1 < planes:
            if four:
                value = _restore(-T.f32(_e2m1(code)), exponent - 1, value)
            else:
                significand, shift = _e4m3(code)
                value = _restore(-T.f32(significand), exponent + shift - 9, value)
        block.sync()


@kernel
def _e2m1(code: T.i32) -> T.i32:
    field = (code >> 1) & 3
    unit = (code & 1) + (2 if field != 0 else 0)
    magnitude = unit << max(field - 1, T.i32(0))
    return -magnitude if (code & 8) != 0 else magnitude


@kernel
def _e4m3(code: T.i32) -> tuple[T.i32, T.i32]:
    field = (code >> 3) & 15
    unit = (code & 7) + (8 if field != 0 else 0)
    return -unit if (code & 128) != 0 else unit, max(field - 1, T.i32(0))


@kernel
def _block_dot(
    codes: Matrix[T.u8], i: T.i64, j: T.i64, lhs: T.i64, rhs: T.i64, four: bool, begin: T.i64, end: T.i64
) -> T.f32:
    if four:
        small = T.i32(0)
        for offset in range(begin // 2, end // 2):
            a = T.i32(codes[lhs + offset, i])
            b = T.i32(codes[rhs + offset, j])
            small += _e2m1(a) * _e2m1(b) + _e2m1(a >> 4) * _e2m1(b >> 4)
        return T.f32(small)
    wide = T.i64(0)
    for offset in range(begin, end):
        left, u = _e4m3(T.i32(codes[lhs + offset, i]))
        right, v = _e4m3(T.i32(codes[rhs + offset, j]))
        wide += T.i64(left * right) << T.i64(u + v)
    return T.f32(wide)


@kernel
def _mixed_dot(codes: Matrix[T.u8], i: T.i64, j: T.i64, lhs: T.i64, rhs: T.i64, begin: T.i64, end: T.i64) -> T.f32:
    """E2M1 times E4M3 in units of 1/1024. The group sum fits in signed 28 bits."""
    total = T.i32(0)
    for pair in range(begin // 2, end // 2):
        a = T.i32(codes[lhs + pair, i])
        b, u = _e4m3(T.i32(codes[rhs + pair * 2, j]))
        c, v = _e4m3(T.i32(codes[rhs + pair * 2 + 1, j]))
        total += (_e2m1(a) * b) << u
        total += (_e2m1(a >> 4) * c) << v
    return T.f32(total)


@kernel
def _restore(part: T.f32, exponent: T.i32, addend: T.f32) -> T.f32:
    """Split the power into normal factors. Fuse subtraction when a rounded plane reaches 2**128."""
    high = max(T.i32(-126), min(exponent, T.i32(127)))
    low = max(exponent, T.i32(-192)) - high
    first = math.bitcast((low + 127) << 23, T.f32)
    last = math.bitcast((high + 127) << 23, T.f32)
    return math.fma(part * first, last, addend)


@kernel
def integer_gram(
    codes: Matrix[T.u8],
    scales: Matrix[T.u8],
    masks: Matrix[T.u32] | None,
    out: Matrix[T.f32],
    four: bool,
    tail_four: bool,
    sparse: bool,
    degree: int,
    planes: int,
    groups: int,
    tiles: int,
    c: Matrix[T.f32] | None,
    alpha: T.f32,
    beta: T.f32,
    shift: T.f32,
    upper: bool,
    add: bool,
) -> None:
    """Visit matching halves of 32-column groups in descending total degree."""
    static_assert(degree >= 0, "degree must be nonnegative")
    p, q = _triangle(T.i64(block.index().x), tiles)
    rank = T.i64(block.thread_rank())
    i, j = p * 16 + rank // 16, q * 16 + rank % 16
    if j <= i and i < out.shape[0]:
        total = T.f32(0)
        invalid = False
        for step in range(degree + 1):
            order = degree - step
            for group in range(groups):
                first = group * planes
                common = T.u32(0xFFFFFFFF)
                if sparse and masks is not None:
                    common = masks[group, i] & masks[group, j]
                if four and step == 0:
                    invalid = invalid or scales[first + planes - 1, i] == 255 or scales[first + planes - 1, j] == 255
                if not four or common != 0:
                    begin = T.i64(16) if (common & 65535) == 0 else T.i64(0)
                    end = T.i64(16) if (common >> 16) == 0 else T.i64(32)
                    start = max(0, order + 1 - planes) if planes <= degree else 0
                    for plane in range(start, order + 1 - start):
                        lhs, rhs = first + plane, first + order - plane
                        a, b = T.i32(scales[lhs, i]), T.i32(scales[rhs, j])
                        if not four and (a == 255 or b == 255):
                            total = math.sqrt(T.f32(-1))
                        elif four or common != 0:
                            left = _offset(group, plane, planes, four, tail_four)
                            right = _offset(group, order - plane, planes, four, tail_four)
                            small_a = four if plane == 0 else tail_four
                            small_b = four if order == plane else tail_four
                            if small_a and small_b:
                                part = _block_dot(codes, i, j, left, right, True, begin, end)
                                bias = 256
                            elif small_a:
                                part = _mixed_dot(codes, i, j, left, right, begin, end)
                                bias = 264
                            elif small_b:
                                part = _mixed_dot(codes, j, i, right, left, begin, end)
                                bias = 264
                            else:
                                part = _block_dot(codes, i, j, left, right, False, begin, end)
                                bias = 272
                            total += _restore(part, a + b - bias, T.f32(0))
        if invalid:
            total = math.sqrt(T.f32(-1))
        store_symmetric(c, out, i, j, alpha * total, beta, shift, upper, add)


def integer_stages(
    x: Tensor | PackedRows,
    gram: Tensor,
    groups: int,
    four: bool,
    tail_four: bool,
    cover: bool,
    reuse: bool,
    degree: int,
    planes: int,
    c: Tensor | None,
    alpha: float,
    beta: float,
    shift: float,
    upper: bool,
) -> list[Launch]:
    n = gram.shape[0]
    slots = groups * planes
    tiles = (n + 15) // 16
    sparse = isinstance(x, PackedRows)
    width = (16 if four else 32) + (planes - 1) * (16 if tail_four else 32)
    codes = gram.device._empty(T.u8, groups * width, n)
    scales = gram.device._empty(T.u8, slots, n)
    masks = gram.device._empty(T.u32, groups, n) if sparse else None
    if reuse:
        private_workspace(codes, scales, *((masks,) if masks is not None else ()))
    load = _sparse if sparse else _dense
    return [
        Launch(
            "pack.0.",
            pack_mx,
            (x, codes, scales, masks, load, four, tail_four, cover, sparse, groups, planes),
            Blocks(n * groups, threads=32),
        ),
        Launch(
            "",
            integer_gram,
            (
                codes,
                scales,
                masks,
                gram,
                four,
                tail_four,
                sparse,
                degree,
                planes,
                groups,
                tiles,
                c,
                alpha,
                beta,
                shift,
                upper,
                beta != 0,
            ),
            Blocks(tiles * (tiles + 1) // 2, threads=256),
        ),
    ]
