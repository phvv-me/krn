"""Block-scaled quantization inside a kernel: codes and scales of a float vector, and back.

The format is the types of the arrays the caller passes. The codes hold the element format (fp8, fp6 or fp4), the
scales hold the scale format, and a block is `codes.shape[0] // scales.shape[0]` values. One body serves MXFP8, MXFP6
and MXFP4; NVFP4 has its own pair, since its E4M3 scale and tensor scale follow another rule. The block sizes, scale
formats and roundings are stated on the classes in `krn.quantization`, which these bodies must match.

MX (OCP Microscaling Formats v1.0): a block of 32 takes the e8m0 scale 2^(floor(log2 amax) - emax), where emax is the
largest exponent of the element format, found by saturating a large value into it. A block of zeros takes scale 1, and
a block holding a NaN takes the NaN scale, with NaN elements. NVFP4 (NVIDIA): a block of 16 takes the E4M3 scale
amax / 6 / tensor_scale, rounded to E4M3, and its elements are x / (scale * tensor_scale) in the element format. The
caller passes tensor_scale = amax_tensor / (448 * 6), since a kernel holds no whole-tensor reduction yet.

An integer with a scale is the same storage with integer codes (`quantize_integers`): an `i8`, `i16` or `i32`
code times the power of two of its block, where the block is a value, a row, a tile or the whole vector by the
length of the scales array. `dequantize` reads it back as it reads MX codes. `scaled_product` and `scaled_sum` are
the arithmetic that carries the scale: the codes are multiplied or added as integers and the scales follow.
`quantize_affine` and `dequantize_affine` are the other integer form, a float32 scale and a zero point a block
(owner, 2026-11-18), which holds a range that is not centered on zero in every code.

A function of a block-scaled vector returns the same format with new scales: `mapped`.
"""

from krn import items, kernel, math
from krn import types as T


@kernel
def quantize(x, codes, scales) -> None:
    """MX codes and e8m0 scales of the float vector `x`, one scale a block.

    A block is `codes.shape[0] // scales.shape[0]` values."""
    size = codes.shape[0] // scales.shape[0]
    saturated = T.f32(2.0**100).to(codes.dtype).to(T.f32)  # a value past every format saturates to its maximum
    emax = math.ilogb(saturated)
    for b in items(scales.shape[0]):
        amax = T.f32(0.0)
        bad = False
        for j in range(size):
            value = x[b * size + j]
            bad = bad or math.isnan(value)
            amax = math.max(amax, math.abs(value))
        scale = block_scale(amax, bad, emax)
        scales[b] = scale.to(scales.dtype)
        for j in range(size):
            codes[b * size + j] = (x[b * size + j] / scale).to(codes.dtype)


@kernel
def block_scale(amax: T.f32, bad, emax: T.i32) -> T.f32:
    """The MX scale of a block whose largest size is `amax`: 2^(floor(log2 amax) - emax), inside an e8m0.

    A block of zeros takes 1, and a block that holds a NaN (`bad`) takes the NaN scale."""
    if bad:
        return math.sqrt(T.f32(-1.0))
    if amax > 0.0:
        return math.exp2(T.f32(math.min(math.max(math.ilogb(amax) - emax, T.i32(-127)), T.i32(127))))
    return T.f32(1.0)


@kernel
def mapped(function, codes, scales, out, out_scales) -> None:
    """`function` of each value of an MX vector, as MX codes and scales of the same format.

    A function of a block-scaled value returns its format with new scales (owner, 2026-11-20). A block is decoded
    with its scale, the kernel `function` is applied in float32, and the results take the scale of their own block
    by the rule of `quantize`. No hardware computes a function in a block-scaled format: PTX has the conversions
    (`cvt`) and the block-scaled product (`mma.block_scale` on sm_120a, `tcgen05.mma` on sm_100a) alone, NVVM IR has
    no type or intrinsic for one, and a library dequantizes, computes and quantizes again (TensorRT's dynamic
    quantization, Microsoft's MX library). The function runs twice an element, once for the scale and once for the
    code, since a kernel holds no array of a block's results. An NVFP4 vector takes the 3 steps (`dequantize_nvfp4`,
    the function, `quantize_nvfp4`) until a block-scaled value is one argument: its 2 tensor scales would give a
    fused kernel 7 parameters."""
    size = codes.shape[0] // scales.shape[0]
    emax = math.ilogb(T.f32(2.0**100).to(out.dtype).to(T.f32))  # a value past every format saturates to its maximum
    for b in items(scales.shape[0]):
        held = scales[b].to(T.f32)
        amax = T.f32(0.0)
        bad = False
        for j in range(size):
            value = function(codes[b * size + j].to(T.f32) * held)
            bad = bad or math.isnan(value)
            amax = math.max(amax, math.abs(value))
        scale = block_scale(amax, bad, emax)
        out_scales[b] = scale.to(out_scales.dtype)
        for j in range(size):
            out[b * size + j] = (function(codes[b * size + j].to(T.f32) * held) / scale).to(out.dtype)


@kernel
def dequantize(codes, scales, out) -> None:
    """The float vector of codes and scales, each code times its block's scale.

    It is exact in float32 for MX codes and for integer codes of 24 bits and fewer, and rounded once for wider
    integers."""
    size = codes.shape[0] // scales.shape[0]
    for i in items(codes.shape[0]):
        out[i] = codes[i].to(T.f32) * scales[i // size].to(T.f32)


@kernel
def quantize_integers(x, codes, scales) -> None:
    """Integer codes and e8m0 scales of the float vector `x`, one power-of-two scale a block.

    A block is `codes.shape[0] // scales.shape[0]` values: a block of 1 is a scale a value, a block the length of a
    row or a tile is one for it, and one scale covers the whole vector.

    A block takes the scale 2^(floor(log2 amax) - digits), where `digits` is the bits of a code after its sign and its
    first bit, so the largest value of a block uses every bit of a code. A value over its scale is exact, and is
    rounded to the nearest whole number, a tie to the even one; a value that rounds up to the first number past the
    type is held at the top of it. A block of zeros takes the scale 1, and a block holding a NaN takes the NaN scale
    with zero codes, so `dequantize` gives a NaN for each of its values. The least scale is 2^-126, the least
    normal float32, since a device may read a smaller one as zero."""
    size = codes.shape[0] // scales.shape[0]
    digits = T.info(codes.dtype).bits - 2
    top = math.nextafter(math.exp2(T.f32(digits + 1)), T.f32(0.0))
    for b in items(scales.shape[0]):
        amax = T.f32(0.0)
        bad = False
        for j in range(size):
            value = x[b * size + j]
            bad = bad or math.isnan(value)
            amax = math.max(amax, math.abs(value))
        power = math.exp2(T.f32(math.min(math.max(math.ilogb(amax) - digits, T.i32(-126)), T.i32(127))))
        scale = math.sqrt(T.f32(-1.0)) if bad else power if amax > 0.0 else T.f32(1.0)
        scales[b] = scale.to(scales.dtype)
        for j in range(size):
            whole = math.min(math.max(math.rint(x[b * size + j] / scale), -top), top)
            codes[b * size + j] = (T.f32(0.0) if bad else whole).to(codes.dtype)


@kernel
def scaled_product(a, a_scales, b, b_scales, codes, scales) -> None:
    """The product of 2 vectors of integer codes with block scales: `codes` and `scales` of a * b.

    A code of the result is the product of the 2 codes in the integer type of `codes`, and a scale the product of the
    2 scales, so the product is exact where `codes` has twice the bits of the operands and the scale is a normal
    float32; past that a code wraps, as an integer does, and a scale is held at the end of e8m0. The 3 vectors share
    one block size, and a NaN scale stays one."""
    size = codes.shape[0] // scales.shape[0]
    for block in items(scales.shape[0]):
        scales[block] = (a_scales[block].to(T.f32) * b_scales[block].to(T.f32)).to(scales.dtype)
        for j in range(size):
            spot = block * size + j
            codes[spot] = a[spot].to(codes.dtype) * b[spot].to(codes.dtype)


@kernel
def moved_to_scale[I: T.sint](code: I, places: T.i32) -> I:
    """`code` divided by 2**places and rounded to the nearest whole number, a tie to the even one.

    A code moved to a scale that is `places` powers of two coarser, in the integer type of the code. Past the bits
    of the type less 2 nothing is left of a code."""
    most = T.info(code.dtype).bits - 2
    one = code * 0 + 1
    shift = math.min(places, T.i32(most)).to(code.dtype)
    whole = code >> shift
    rest = code - (whole << shift)
    half = (one << shift) >> one
    raised = (rest > half) or ((rest == half) and (whole % 2 != 0))
    moved = whole + math.where(raised and (places > 0), one, one * 0)
    return math.where(places > most, one * 0, moved)


@kernel
def scaled_sum(a, a_scales, b, b_scales, codes, scales) -> None:
    """The sum of 2 vectors of integer codes with block scales: `codes` and `scales` of a + b.

    A block of the result takes the coarser of the 2 scales, and the codes of the finer operand move to it, each
    rounded to the nearest whole number with a tie to the even one, as a float sum drops the low bits of its smaller
    operand. The sum of 2 codes is taken in the integer type of `codes`, which holds every sum when it is wider than
    the operands and wraps past its ends as an integer does. The 3 vectors share one block size, and a NaN scale
    stays one."""
    size = codes.shape[0] // scales.shape[0]
    for block in items(scales.shape[0]):
        first, second = a_scales[block].to(T.f32), b_scales[block].to(T.f32)
        bad = math.isnan(first) or math.isnan(second)
        coarse = math.max(first, second)
        scales[block] = (first + second if bad else coarse).to(scales.dtype)
        left_places = math.ilogb(T.f32(1.0) if bad else coarse / first)
        right_places = math.ilogb(T.f32(1.0) if bad else coarse / second)
        for j in range(size):
            spot = block * size + j
            left = moved_to_scale(a[spot].to(codes.dtype), left_places)
            right = moved_to_scale(b[spot].to(codes.dtype), right_places)
            codes[spot] = left + right


@kernel
def quantize_affine(x, codes, scales, zeros) -> None:
    """Integer codes of the float vector `x` with a float32 scale and a zero point a block.

    It is the form int8 inference uses: a value is scale * (code - zero). The codes are `i8`, `u8`, `i16` or `u16`,
    and a block is `codes.shape[0] // scales.shape[0]` values: one, a row or a tile, or the whole vector.

    A block takes the scale (high - low) / (top - bottom), where low and high are its least and its largest value
    with zero taken among them, so that zero is itself a code, and bottom and top are the ends of the type of the
    codes. Its zero point is bottom - low / scale, rounded to the nearest whole number. A code is x / scale rounded
    to the nearest whole number, a tie to the even one, plus the zero point, held at the ends of the type. A block
    that is zero everywhere takes the scale 1, and a block holding a NaN takes a NaN scale with zero codes, so
    `dequantize_affine` gives a NaN for each of its values."""
    size = codes.shape[0] // scales.shape[0]
    bottom, top = T.f32(T.info(codes.dtype).min), T.f32(T.info(codes.dtype).max)
    for block in items(scales.shape[0]):
        low, high, bad = T.f32(0.0), T.f32(0.0), False
        for j in range(size):
            value = x[block * size + j]
            bad = bad or math.isnan(value)
            low, high = math.min(low, value), math.max(high, value)
        spread = (high - low) / (top - bottom)
        scale = math.sqrt(T.f32(-1.0)) if bad else spread if high > low else T.f32(1.0)
        zero = T.f32(0.0) if bad else math.min(math.max(math.rint(bottom - low / scale), bottom), top)
        scales[block] = scale
        zeros[block] = zero.to(zeros.dtype)
        for j in range(size):
            spot = block * size + j
            whole = T.f32(0.0) if bad else math.min(math.max(math.rint(x[spot] / scale) + zero, bottom), top)
            codes[spot] = whole.to(codes.dtype)


@kernel
def dequantize_affine(codes, scales, zeros, out) -> None:
    """The float vector of affine codes, in float32.

    A value is scale * (code - zero) for each code and the scale and zero point of its block."""
    size = codes.shape[0] // scales.shape[0]
    for i in items(codes.shape[0]):
        out[i] = scales[i // size] * (codes[i].to(T.f32) - zeros[i // size].to(T.f32))


@kernel
def quantize_nvfp4(x, codes, scales, tensor_scale: T.f32) -> None:
    """NVFP4 codes (e2m1) and E4M3 block scales of the float vector `x`, one scale per block of 16 values."""
    size = codes.shape[0] // scales.shape[0]
    for b in items(scales.shape[0]):
        amax = T.f32(0.0)
        bad = False
        for j in range(size):
            value = x[b * size + j]
            bad = bad or math.isnan(value)
            amax = math.max(amax, math.abs(value))
        stored = ((amax / T.info(codes.dtype).max) / tensor_scale).to(scales.dtype)
        if bad:
            stored = math.sqrt(T.f32(-1.0)).to(scales.dtype)
        scales[b] = stored
        divisor = stored.to(T.f32) * tensor_scale
        for j in range(size):
            value = x[b * size + j]
            element = T.f32(0.0)
            if divisor != 0.0:
                element = value / divisor
            codes[b * size + j] = element.to(codes.dtype)


@kernel
def dequantize_nvfp4(codes, scales, tensor_scale: T.f32, out) -> None:
    """The float vector of NVFP4 codes, E4M3 scales and the tensor scale, in float32.

    A value is (code * scale) * tensor_scale."""
    size = codes.shape[0] // scales.shape[0]
    for i in items(codes.shape[0]):
        out[i] = codes[i].to(T.f32) * scales[i // size].to(T.f32) * tensor_scale
