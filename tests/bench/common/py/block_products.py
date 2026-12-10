from dataclasses import replace
from functools import partial
from typing import NoReturn

import krn
from krn import T, block, items, kernel, lib, zeros
from krn.errors import TargetError
from krn.facts.targets import Dtype, all_targets
from krn.quantization import E8M0
from tests.bench.common.py.block_operands import measure, read_code, scaled_value
from tests.bench.common.py.product_panels import traffic

RUN = 32  # the k an e8m0 scale covers in `kind::mxf8f6f4.block_scale.scale_vec::1X`
# the runs the matrix unit sums before its partial sum is added to the total in f32: the RTX 5080's block-scaled mma
# rounds its sum toward zero, which over k = 2^20 drifts 0.26 off a GEMV row and 0.002 with partial sums of 4 runs
SUMMED = 4
CODES = {4: (T.f4e2m1, Dtype.F4E2M1), 6: (T.f6e2m3, Dtype.F6E2M3), 8: (T.f8e4m3fn, Dtype.F8E4M3FN)}


@kernel
def decode_panel(
    codes, scales, table, out, bits: int, width: int, row_stride: int, col_stride: int, factor: T.f32, symmetric: int
):
    for row, col in items(out):
        lane = row * row_stride + col * col_stride
        if symmetric != 0 and row < col:
            lane = col * row_stride + row * col_stride
        out[row, col] = scaled_value(codes, scales, table, lane, bits, width, factor).to(out.dtype)


@kernel
def unpack_panel(codes, table, out, bits: int):
    for row, col in items(out):
        out[row, col] = table[read_code(codes, row * out.shape[1] + col, bits)].to(out.dtype)


@kernel
def scaled_product(a, a_scales, w, w_scales, out, bm=64, bn=64):
    rows, cols = block.tile(bm, bn)
    acc = zeros(T.f32, bm, bn)
    steps = a.shape[1] // RUN
    for start in range(0, steps, SUMMED):
        part = zeros(T.f32, bm, bn)
        for step in range(start, min(start + SUMMED, steps)):
            first = T.u32(step)
            ks, runs = first.tile(RUN), first.tile(1)
            part += a[rows, ks].scaled(a_scales[rows, runs]) @ w[cols, ks].scaled(w_scales[cols, runs]).transpose()
        acc += part
    out[rows, cols] = acc


class ScaledPlan:
    """The product of two MX panels in the matrix unit's block-scaled form, `out` as `lib.plan_matmul`'s plan holds
    it: the codes are unpacked to one byte a code, the instruction's form, and multiplied with their e8m0 scales."""

    def __init__(self, panels, scales, out) -> None:
        self.panels, self.scales, self.out = panels, scales, out

    def __call__(self):
        scaled_product(self.panels[0], self.scales[0], self.panels[1], self.scales[1], self.out)
        return self.out


def _native(operands, device, transpose_a: bool, symmetric: bool) -> bool:
    """Whether the device's matrix unit multiplies these MX panels as they are."""
    a, b, _ = operands
    if transpose_a or symmetric or a.block != RUN or a.bits != b.bits or a.bits not in CODES:
        return False
    code = CODES[a.bits][1]
    return a.tensor_scale == 1 and device.target.matrix_scaled(code, code, E8M0, RUN) is not None


def _refuse_decoded(operands, device, transpose_a: bool, symmetric: bool) -> NoReturn:
    """Codes under 8 bits that the bench's block-scaled kernel does not take on this device, refused by why: a matrix
    unit with no block-scaled instruction for them, or a form of the product the kernel does not take yet. A type under
    8 bits runs on its target's own instruction or not at all, never decoded."""
    a, b, _ = operands
    arch, code = device.target.arch, CODES[min(a.bits, b.bits)][1]
    feature = f"the bench's block-scaled product of {a.bits}-bit by {b.bits}-bit codes"
    never = "and a type under 8 bits runs on its target's own instruction, never decoded"
    if device.target.matrix_scaled(code, code, E8M0, RUN) is None:
        taking = ", ".join(t.arch for t in all_targets() if t.matrix_scaled(code, code, E8M0, RUN) is not None)
        raise TargetError(
            feature,
            arch,
            f"the matrix unit of {arch} has no block-scaled instruction for {code} codes, {never}",
            f"run it on {taking}, or hold the operands in an 8-bit format (MXFP8)",
        )
    if a.bits != b.bits:
        form, instead = "codes of two formats", "hold both operands in one format"
    elif a.block != RUN or a.tensor_scale != 1:
        form, instead = (
            "NVFP4's e4m3 scales over runs of 16 with a tensor scale",
            "hold 4-bit codes in MXFP4 (e8m0 scales over runs of 32), or the operands in an 8-bit format (MXFP8)",
        )
    elif transpose_a:
        form, instead = (
            "a transposed left panel",
            "store the left operand's codes as rows of k, transposed once before the timed call, and plan the product "
            "without `transpose_a`",
        )
    else:
        form, instead = (
            "a symmetric panel read from one triangle",
            "store both triangles of the symmetric operand's codes and plan the product without `symmetric`",
        )
    raise TargetError(
        feature,
        arch,
        f"the matrix unit of {arch} multiplies {code} codes with their block scales, but the bench's kernel of it does "
        f"not take {form} yet, {never}",
        instead,
    )


def _native_plan(operands, left_shape, right_shape, device):
    """The unpackers of both panels, run on every timed call, and the block-scaled product."""
    a, b, _ = operands
    element = CODES[a.bits][0]
    k = left_shape[1] + (-left_shape[1] % RUN)
    table = krn.tensor(a.table, device=device)
    unpackers, panels, scales = [], [], []
    for packed, rows in ((a, left_shape[0]), (b, right_shape[1])):
        panel = krn.empty((rows, k), dtype=element, device=device)
        unpack = partial(unpack_panel, krn.tensor(packed.codes, device=device), table, panel, packed.bits)
        unpack()
        unpackers.append(unpack)
        panels.append(panel)
        scales.append(krn.tensor(packed.scales.reshape(rows, k // RUN), device=device))
    out = krn.empty((left_shape[0], right_shape[1]), dtype=T.f32, device=device)
    return unpackers, ScaledPlan(panels, scales, out)


def product_plan(operands, left_shape, right_shape, device, *, transpose_a=False, symmetric=False):
    """The unpackers to run on every timed call, the product, and the bytes a call moves on the route the device takes:
    the block-scaled product where its matrix unit scales these panels, else the decoded panels through `lib`, which
    only 8-bit codes take: codes under 8 bits run on the matrix unit's instruction or are refused by name."""
    native = _native(operands, device, transpose_a, symmetric)
    moved = traffic(operands, left_shape[::-1] if transpose_a else left_shape, right_shape, native=native)
    if native:
        return *_native_plan(operands, left_shape, right_shape, device), moved
    a, b, narrow = operands
    if min(a.bits, b.bits) < 8:
        _refuse_decoded(operands, device, transpose_a, symmetric)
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
    return decoders, lib.plan_matmul(left, right, out=result), moved


def check_product(data, bench, device, transpose_a=False):
    left, right = data.inputs
    decoders, plan, moved = product_plan(data.encoded, left.shape, right.shape, device, transpose_a=transpose_a)
    data.work = replace(data.work, bytes=moved)
    data.check(measure(bench, decoders, plan).numpy())
