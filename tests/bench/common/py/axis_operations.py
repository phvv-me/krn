from functools import partial

import krn
from krn import Kernel, Matrix, T, items, kernel, la, math
from tests.bench.common.py.block_operands import decode


@kernel
def row_norm(x: Matrix[T.fp], out: T.vf32, *, norm: Kernel) -> None:
    for row in items(out):
        out[row] = norm(x[row, :].to(T.f32))


def apply_decoded(unpack, apply):
    unpack()
    return apply()


def check_axis(data, bench, device, function):
    (values,) = data.inputs
    if data.encoded:
        (operand,) = data.encoded
        codes, scales, table = (krn.tensor(a, device=device) for a in (operand.codes, operand.scales, operand.table))
        x = krn.empty(values.shape, dtype=T.f32, device=device)
        unpack = partial(
            decode, codes, scales, table, x.reshape(-1), operand.bits, operand.block, float(operand.tensor_scale)
        )
    else:
        x = krn.tensor(values, device=device)
    magnitude = function in ("l1", "l2", "frobenius")
    if magnitude:
        rows = x.reshape(1, -1) if function == "frobenius" else x.reshape(-1, values.shape[-1])
        out = krn.empty(rows.shape[0], dtype=T.f32, device=device)
        apply = partial(row_norm, rows, out, norm=partial(la.norm, ord=1 if function == "l1" else 2))
    elif function in ("layer", "rms"):
        center = math.mean if function == "layer" else la.origin
        apply = partial(la.normalize, x, 1, center=center, scale=partial(math.rms, eps=1e-5))
    else:
        apply = partial(la.softmax if function == "softmax" else la.log_softmax, x)
    result = bench(apply_decoded)(unpack, apply) if data.encoded else bench(apply)()
    if magnitude:
        shape = () if function == "frobenius" else values.shape[:-1]
        data.check(out.numpy().reshape(shape))
    else:
        data.check(result.numpy())
