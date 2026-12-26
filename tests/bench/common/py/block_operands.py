"""Packed block-scaled vector inputs for the leaderboard. The oracle decodes the rounded lane values before packing."""

from dataclasses import dataclass
from functools import partial

import ml_dtypes
import numpy as np

import krn
from krn import Kernel, T, Vector, items, kernel
from krn import quantization as quant

FORMATS = {fmt.name: fmt() for fmt in (quant.MXFP4, quant.NVFP4, quant.MXFP6, quant.MXFP8)}
ELEMENT = {
    quant.E2M1: ml_dtypes.float4_e2m1fn,
    quant.E2M3: ml_dtypes.float6_e2m3fn,
    quant.E4M3FN: ml_dtypes.float8_e4m3fn,
}


@dataclass(frozen=True)
class Operand:
    codes: np.ndarray
    scales: np.ndarray
    tensor_scale: np.float32
    bits: int
    block: int
    table: np.ndarray


def encode(values: np.ndarray, fmt: quant.BlockFormat) -> tuple[np.ndarray, Operand]:
    block = fmt.block[1]
    rows = np.pad(values.reshape(-1), (0, -values.size % block)).reshape(-1, block)
    maximum = np.max(np.abs(rows), axis=1)
    tensor_scale = np.float32(1)
    if fmt.tensor_scale is not None:
        peak = maximum.max(initial=0)
        if peak:
            tensor_scale = np.float32(peak / (fmt.scale.max * fmt.elem.max))
        scales = (maximum / tensor_scale / fmt.elem.max).astype(ml_dtypes.float8_e4m3fn)
    else:
        exponent = np.frexp(maximum)[1] - 1 - (np.frexp(fmt.elem.max)[1] - 1)
        scales = np.where(maximum == 0, 1, np.exp2(np.clip(exponent, -127, 127).astype(np.float32))).astype(
            ml_dtypes.float8_e8m0fnu
        )
    factor = scales.astype(np.float32)[:, None] * tensor_scale
    normalized = np.divide(rows, factor, out=np.zeros_like(rows), where=factor != 0)
    lanes = np.clip(normalized, -fmt.elem.max, fmt.elem.max).astype(ELEMENT[fmt.elem])
    decoded = (lanes.astype(np.float32) * factor).ravel()[: values.size]
    bits = fmt.elem.bits
    raw = lanes.view(np.uint8).ravel()
    if bits == 4:
        raw = raw[::2] | (raw[1::2] << 4)
    elif bits == 6:
        a, b, c, d = raw.reshape(-1, 4).T
        packed = np.empty((a.size, 3), dtype=np.uint8)
        packed[:, 0] = a | (b << 6)
        packed[:, 1] = (b >> 2) | (c << 4)
        packed[:, 2] = (c >> 4) | (d << 2)
        raw = packed.ravel()
    raw = raw[: -(-(values.size * bits) // 8)]
    return decoded.reshape(values.shape), Operand(
        raw, scales, tensor_scale, bits, block, np.asarray(fmt.elem.table, np.float32)
    )


@kernel
def read_code(codes: T.vu8, i: T.Integer, bits: int) -> T.u32:
    bit = i * bits
    offset = bit % 8
    byte = bit // 8
    word = codes[byte].to(T.u32)
    if offset + bits > 8:
        word = word | (codes[byte + 1].to(T.u32) << 8)
    return (word >> offset.to(T.u32)) & T.u32((1 << bits) - 1)


@kernel
def scaled_value(
    codes: T.vu8, scales: Vector[T.Scalar], table: T.vf32, i: T.Integer, bits: int, width: int, tensor_scale: T.f32
) -> T.f32:
    return table[read_code(codes, i, bits)] * (scales[i // width].to(T.f32) * tensor_scale)


@kernel
def scaled_each(
    codes: T.vu8, scales: Vector[T.Scalar], table: T.vf32, out: T.vf32, fn: Kernel, bits: int, width: int, factor: T.f32
) -> None:
    for i in items(out):
        out[i] = fn(scaled_value(codes, scales, table, i, bits, width, factor))


@kernel
def decode(
    codes: T.vu8, scales: Vector[T.Scalar], table: T.vf32, out: T.vf32, bits: int, width: int, factor: T.f32
) -> None:
    for i in items(out):
        out[i] = scaled_value(codes, scales, table, i, bits, width, factor)


def prepare_inputs(dtype: str, inputs: tuple[np.ndarray, ...], output_elements: int):
    """Quantize a contiguous row-major stream and count its packed inputs and FP32 output."""
    fmt = FORMATS[dtype]
    decoded, operands = zip(*(encode(array, fmt) for array in inputs), strict=True)
    moved = sum(a.codes.nbytes + a.scales.nbytes for a in operands) + 4 * output_elements
    if fmt.tensor_scale is not None:
        moved += len(operands) * 4
    return decoded, operands, moved


def prepare_decoded(dtype, inputs, output_elements):
    """Count the FP32 intermediate written by the decoder and read by the operation."""
    decoded, operands, moved = prepare_inputs(dtype, inputs, output_elements)
    return decoded, operands, moved + 8 * sum(x.size for x in inputs)


def place_inputs(data, device):
    """Place the real operands once. Packed inputs have a decoder to run on every timed call."""
    if not data.encoded:
        return tuple(krn.tensor(x, device=device) for x in data.inputs), ()
    tensors, unpack = [], []
    for host, operand in zip(data.inputs, data.encoded, strict=True):
        buffers = [krn.tensor(x, device=device) for x in (operand.codes, operand.scales, operand.table)]
        x = krn.empty(host.shape, dtype=T.f32, device=device)
        unpack.append(
            partial(decode, *buffers, x.reshape(-1), operand.bits, operand.block, float(operand.tensor_scale))
        )
        tensors.append(x)
    return tuple(tensors), tuple(unpack)


def measure(bench, unpack, fn, *args, **kwargs):
    if not unpack:
        return bench(fn)(*args, **kwargs)

    def run():
        for decoder in unpack:
            decoder()
        return fn(*args, **kwargs)

    return bench(run)()
