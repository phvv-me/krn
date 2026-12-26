from .. import Kernel, Vector, items, kernel, math
from .. import types as T


@kernel
def quantize[C: T.fp, S: T.fp](x: Vector[T.f32], codes: Vector[C], scales: Vector[S]) -> None:
    """MX codes and e8m0 scales of the float vector `x`, one scale a block."""
    size = codes.shape[0] // scales.shape[0]
    emax = T.info(codes.dtype).emax
    for b in items(scales):
        amax = T.f32(0.0)
        bad = False
        for j in range(size):
            value = x[b * size + j]
            bad = bad or math.isnan(value)
            amax = math.max(amax, math.abs(value))
        scale = block_scale(amax, bad, emax)
        scales[b] = scale
        for j in range(size):
            codes[b * size + j] = normalize(x[b * size + j], scale)


@kernel
def block_scale(amax: T.f32, bad: bool, emax: T.i32) -> T.f32:
    """The MX scale of a block whose largest size is `amax`: 2^(floor(log2 amax) - emax), inside an e8m0."""
    if bad:
        return math.sqrt(T.f32(-1.0))
    if amax > 0.0:
        power = math.min(math.ilogb(amax) - emax, T.i32(127))
        return math.bitcast(T.i32(0x00400000) if power < -126 else (power + 127) << 23, T.f32)
    return T.f32(1.0)


@kernel
def normalize(value: T.f32, scale: T.f32) -> T.f32:
    """Divide by an MX scale without passing a subnormal divisor to the hardware."""
    if math.bitcast(scale, T.i32) == 0x00400000:
        return value * T.f32(2.0**127)
    return value / scale


@kernel
def restore(value: T.f32, scale: T.f32) -> T.f32:
    """Keep the smallest MX scale normal until the final multiply."""
    if math.bitcast(scale, T.i32) == 0x00400000:
        return (value * 0.5) * T.f32(2.0**-126)
    return value * scale


@kernel
def mapped[C: T.fp, S: T.fp](
    function: Kernel[..., T.f32], codes: Vector[C], scales: Vector[S], out: Vector[C], out_scales: Vector[S]
) -> None:
    """`function` of each value of an MX vector, as MX codes and scales of the same format."""
    size = codes.shape[0] // scales.shape[0]
    emax = T.info(out.dtype).emax
    for b in items(scales):
        held = scales[b]
        amax = T.f32(0.0)
        bad = False
        for j in range(size):
            value = function(restore(codes[b * size + j], held))
            bad = bad or math.isnan(value)
            amax = math.max(amax, math.abs(value))
        scale = block_scale(amax, bad, emax)
        out_scales[b] = scale
        for j in range(size):
            value = function(restore(codes[b * size + j], held))
            out[b * size + j] = normalize(value, scale)


@kernel
def dequantize[C: T.Scalar, S: T.fp](codes: Vector[C], scales: Vector[S], out: Vector[T.f32]) -> None:
    """The float vector of codes and scales, each code times its block's scale."""
    size = codes.shape[0] // scales.shape[0]
    for b, j in items(scales.shape[0], size):
        i = b * size + j
        out[i] = restore(codes[i].to(T.f32), scales[b])


@kernel
def quantize_integers[C: T.sint, S: T.fp](x: Vector[T.f32], codes: Vector[C], scales: Vector[S]) -> None:
    """Integer codes and e8m0 scales of the float vector `x`, one power-of-two scale a block."""
    size = codes.shape[0] // scales.shape[0]
    digits = T.info(codes.dtype).bits - 2
    top = math.nextafter(math.exp2(T.f32(digits + 1), method="precise"), T.f32(0.0))
    for b in items(scales):
        amax = T.f32(0.0)
        bad = False
        for j in range(size):
            value = x[b * size + j]
            bad = bad or math.isnan(value)
            amax = math.max(amax, math.abs(value))
        place = math.min(math.max(math.ilogb(amax) - digits, T.i32(-126)), T.i32(127))
        power = math.exp2(T.f32(place), method="precise")
        scale = math.sqrt(T.f32(-1.0)) if bad else power if amax > 0.0 else T.f32(1.0)
        scales[b] = scale
        for j in range(size):
            whole = math.min(math.max(math.rint(x[b * size + j] / scale), -top), top)
            codes[b * size + j] = (T.f32(0.0) if bad else whole).to(codes.dtype)


@kernel
def scaled_product[A: T.sint, C: T.sint, S: T.fp](
    a: Vector[A], a_scales: Vector[S], b: Vector[A], b_scales: Vector[S], codes: Vector[C], scales: Vector[S]
) -> None:
    """The product of 2 vectors of integer codes with block scales: `codes` and `scales` of a * b."""
    size = codes.shape[0] // scales.shape[0]
    for block in items(scales):
        scales[block] = a_scales[block].to(T.f32) * b_scales[block].to(T.f32)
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
def scaled_sum[A: T.sint, C: T.sint, S: T.fp](
    a: Vector[A], a_scales: Vector[S], b: Vector[A], b_scales: Vector[S], codes: Vector[C], scales: Vector[S]
) -> None:
    """The sum of 2 vectors of integer codes with block scales: `codes` and `scales` of a + b."""
    size = codes.shape[0] // scales.shape[0]
    for block in items(scales):
        first, second = a_scales[block].to(T.f32), b_scales[block].to(T.f32)
        bad = math.isnan(first) or math.isnan(second)
        coarse = math.max(first, second)
        scales[block] = first + second if bad else coarse
        left_places = math.ilogb(T.f32(1.0) if bad else coarse / first)
        right_places = math.ilogb(T.f32(1.0) if bad else coarse / second)
        for j in range(size):
            spot = block * size + j
            left = moved_to_scale(a[spot].to(codes.dtype), left_places)
            right = moved_to_scale(b[spot].to(codes.dtype), right_places)
            codes[spot] = left + right


@kernel
def quantize_affine[C: T.Integer](
    x: Vector[T.f32], codes: Vector[C], scales: Vector[T.f32], zeros: Vector[T.i32]
) -> None:
    """Integer codes of the float vector `x` with a float32 scale and a zero point a block."""
    size = codes.shape[0] // scales.shape[0]
    bottom, top = T.f32(T.info(codes.dtype).min), T.f32(T.info(codes.dtype).max)
    for block in items(scales):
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
def dequantize_affine[C: T.Integer](
    codes: Vector[C], scales: Vector[T.f32], zeros: Vector[T.i32], out: Vector[T.f32]
) -> None:
    """The float vector of affine codes, in float32."""
    size = codes.shape[0] // scales.shape[0]
    for i in items(codes):
        out[i] = scales[i // size] * (codes[i].to(T.f32) - zeros[i // size].to(T.f32))


@kernel
def quantize_nvfp4[C: T.fp, S: T.fp](
    x: Vector[T.f32], codes: Vector[C], scales: Vector[S], tensor_scale: T.f32
) -> None:
    """NVFP4 codes (e2m1) and E4M3 block scales of the float vector `x`, one scale per block of 16 values."""
    size = codes.shape[0] // scales.shape[0]
    for b in items(scales):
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
            codes[b * size + j] = element


@kernel
def dequantize_nvfp4[C: T.fp, S: T.fp](
    codes: Vector[C], scales: Vector[S], tensor_scale: T.f32, out: Vector[T.f32]
) -> None:
    """The float vector of NVFP4 codes, E4M3 scales and the tensor scale, in float32."""
    size = codes.shape[0] // scales.shape[0]
    for b, j in items(scales.shape[0], size):
        i = b * size + j
        out[i] = codes[i].to(T.f32) * scales[b].to(T.f32) * tensor_scale
