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
"""

from krn import items, kernel, math
from krn import types as T


@kernel
def block_exponent(amax: T.f32) -> T.i32:
    """floor(log2 amax) for a positive finite amax, exact: the log2 estimate is corrected by comparing powers of two.
    `exp2` of an integer is exact on every target for the exponents of a float32 normal, so it stands for `ldexp`."""
    k = math.floor(math.log2(amax))
    if math.exp2(k) > amax:
        k = k - 1.0
    if math.exp2(k + 1.0) <= amax:
        k = k + 1.0
    return T.i32(k)


@kernel
def quantize(x, codes, scales) -> None:
    """MX codes and e8m0 scales of the float vector `x`, one scale per block of `codes.shape[0] // scales.shape[0]`."""
    size = codes.shape[0] // scales.shape[0]
    saturated = T.f32(2.0**100).to(codes.dtype).to(T.f32)  # a value past every format saturates to its maximum
    emax = block_exponent(saturated)
    for b in items(scales.shape[0]):
        amax = T.f32(0.0)
        bad = False
        for j in range(size):
            value = x[b * size + j]
            bad = bad or math.isnan(value)
            amax = math.max(amax, math.abs(value))
        scale = T.f32(1.0)
        if bad:
            scale = math.sqrt(T.f32(-1.0))
        elif amax > 0.0:
            exponent = math.min(math.max(block_exponent(amax) - emax, T.i32(-127)), T.i32(127))
            scale = math.exp2(T.f32(exponent))
        scales[b] = scale.to(scales.dtype)
        for j in range(size):
            codes[b * size + j] = (x[b * size + j] / scale).to(codes.dtype)


@kernel
def dequantize(codes, scales, out) -> None:
    """The float vector of MX codes and scales: each code times its block's scale, exact in float32."""
    size = codes.shape[0] // scales.shape[0]
    for i in items(codes.shape[0]):
        out[i] = codes[i].to(T.f32) * scales[i // size].to(T.f32)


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
    """The float vector of NVFP4 codes, E4M3 scales and the tensor scale: (code * scale) * tensor_scale in float32."""
    size = codes.shape[0] // scales.shape[0]
    for i in items(codes.shape[0]):
        out[i] = codes[i].to(T.f32) * scales[i // size].to(T.f32) * tensor_scale
