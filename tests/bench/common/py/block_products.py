from functools import partial

import krn
from krn import T, items, kernel, lib
from tests.bench.common.py.block_operands import measure, scaled_value


@kernel
def decode_panel(
    codes, scales, table, out, bits: int, width: int, row_stride: int, col_stride: int, factor: T.f32, symmetric: int
):
    for row, col in items(out):
        lane = row * row_stride + col * col_stride
        if symmetric != 0 and row < col:
            lane = col * row_stride + row * col_stride
        out[row, col] = scaled_value(codes, scales, table, lane, bits, width, factor).to(out.dtype)


def product_plan(operands, left_shape, right_shape, device, *, transpose_a=False, symmetric=False):
    a, b, narrow = operands
    scratch = [
        krn.empty(shape, dtype=T.bf16 if narrow else T.f32, device=device) for shape in (left_shape, right_shape)
    ]
    left, right = scratch
    table = krn.tensor(a.table, device=device)
    decoders = []
    k = right.shape[0]
    for packed, out, transposed in zip((a, b), scratch, (transpose_a, True), strict=True):
        stride = k + (-k % packed.block)
        unpack = partial(
            decode_panel,
            krn.tensor(packed.codes, device=device),
            krn.tensor(packed.scales, device=device),
            table,
            out,
            packed.bits,
            packed.block,
            1 if transposed else stride,
            stride if transposed else 1,
            float(packed.tensor_scale),
            int(symmetric),
        )
        unpack()
        decoders.append(unpack)
    left = left.T if transpose_a else left
    result = krn.empty((left.shape[0], right.shape[1]), dtype=T.f32, device=device)
    return decoders, lib.plan_matmul(left, right, out=result)


def check_product(data, bench, device, transpose_a=False):
    left, right = data.inputs
    decoders, plan = product_plan(data.encoded, left.shape, right.shape, device, transpose_a=transpose_a)
    data.check(measure(bench, decoders, plan).numpy())
