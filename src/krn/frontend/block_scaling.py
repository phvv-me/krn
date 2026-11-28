from .. import items, kernel, math
from .. import types as T


@kernel
def quantize(x, codes, scales) -> None:
    """MX codes and e8m0 scales of the float vector `x`, one scale a block."""
    size = codes.shape[0] // scales.shape[0]
    saturated = T.f32(2.0**100).to(codes.dtype).to(T.f32)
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
    """The MX scale of a block whose largest size is `amax`: 2^(floor(log2 amax) - emax), inside an e8m0."""
    if bad:
        return math.sqrt(T.f32(-1.0))
    if amax > 0.0:
        return math.exp2(T.f32(math.min(math.max(math.ilogb(amax) - emax, T.i32(-127)), T.i32(127))))
    return T.f32(1.0)


@kernel
def mapped(function, codes, scales, out, out_scales) -> None:
    """`function` of each value of an MX vector, as MX codes and scales of the same format."""
    size = codes.shape[0] // scales.shape[0]
    emax = math.ilogb(T.f32(2.0**100).to(out.dtype).to(T.f32))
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
    """The float vector of codes and scales, each code times its block's scale."""
    size = codes.shape[0] // scales.shape[0]
    for i in items(codes.shape[0]):
        out[i] = codes[i].to(T.f32) * scales[i // size].to(T.f32)


@kernel
def quantize_integers(x, codes, scales) -> None:
    """Integer codes and e8m0 scales of the float vector `x`, one power-of-two scale a block."""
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
    """The product of 2 vectors of integer codes with block scales: `codes` and `scales` of a * b."""
    size = codes.shape[0] // scales.shape[0]
    for block in items(scales.shape[0]):
        scales[block] = (a_scales[block].to(T.f32) * b_scales[block].to(T.f32)).to(scales.dtype)
        for j in range(size):
            spot = block * size + j
            codes[spot] = a[spot].to(codes.dtype) * b[spot].to(codes.dtype)


@kernel
def moved_to_scale[I: T.sint](code: I, places: T.i32) -> I:
    """`code` divided by 2**places and rounded to the nearest whole number, a tie to the even one."""
    most = T.info(code.dtype).bits - 2
    one = code * 0 + 1
    shift = math.min(places, T.i32(most)).to(code.dtype)
    whole = code >> shift
    rest = code - (whole << shift)
    half = (one << shift) >> one
    raised = (rest > half) or ((rest == half) and (whole % 2 != 0))
    moved = whole + (one if raised and (places > 0) else one * 0)
    return one * 0 if places > most else moved


@kernel
def scaled_sum(a, a_scales, b, b_scales, codes, scales) -> None:
    """The sum of 2 vectors of integer codes with block scales: `codes` and `scales` of a + b."""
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
    """Integer codes of the float vector `x` with a float32 scale and a zero point a block."""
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
    """The float vector of affine codes, in float32."""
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
    """The float vector of NVFP4 codes, E4M3 scales and the tensor scale, in float32."""
    size = codes.shape[0] // scales.shape[0]
    for i in items(codes.shape[0]):
        out[i] = codes[i].to(T.f32) * scales[i // size].to(T.f32) * tensor_scale
