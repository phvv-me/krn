"""One item reads an interleaved RGB pixel and writes its luma."""

from kbench import setup

import krn
from krn import Matrix, T, Vector, items, kernel
from tests.bench.common.py.block_operands import scaled_value


@kernel
def luma(r: T.f32, g: T.f32, b: T.f32) -> T.f32:
    return 0.299 * r + 0.587 * g + 0.114 * b


@kernel
def grayscale[E: T.fp](rgb: Matrix[E], gray: Vector[E]) -> None:
    for i in items(gray):
        gray[i] = luma(rgb[i, 0].to(T.f32), rgb[i, 1].to(T.f32), rgb[i, 2].to(T.f32))


@kernel
def scaled_grayscale(
    codes: T.vu8, scales: Vector[T.Scalar], table: T.vf32, gray: T.vf32, bits: int, width: int, factor: T.f32
) -> None:
    for i in items(gray):
        r = scaled_value(codes, scales, table, 3 * i, bits, width, factor)
        g = scaled_value(codes, scales, table, 3 * i + 1, bits, width, factor)
        b = scaled_value(codes, scales, table, 3 * i + 2, bits, width, factor)
        gray[i] = luma(r, g, b)


@setup
def check(data, bench, device):
    if data.encoded:
        (a,) = data.encoded
        buffers = [krn.tensor(x, device=device) for x in (a.codes, a.scales, a.table)]
        gray = krn.empty(data.sizes["n"], dtype=T.f32, device=device)
        bench(scaled_grayscale)(*buffers, gray, a.bits, a.block, float(a.tensor_scale))
    else:
        rgb = krn.tensor(data.inputs[0], device=device)
        gray = krn.empty(rgb.shape[0], dtype=rgb.dtype, device=device)
        bench(grayscale)(rgb, gray)
    data.check(gray.numpy())
