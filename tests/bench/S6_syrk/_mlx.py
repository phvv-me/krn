import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy

from tests.bench.common.py.dense_operand import dense
from tests.bench.common.py.gram_rows import bands, merge
from tests.bench.common.py.mlx_rows import compressed

from . import common


def gram(packed):
    x, ids, unit = bands(packed)
    rows = x.astype(mx.float32)
    out = merge(rows @ rows.swapaxes(1, 2), ids, unit)
    mx.async_eval(out)
    return out


def whole(x):
    """Both halves, since MLX has no update of one."""
    rows = x.astype(mx.float32)
    out = rows @ rows.T
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    if data.structure == "symmetric":
        operand, product = dense(data, data.inputs[0], hold), whole
        mx.eval(operand)
        data.product_route = "mlx_dense_matmul"
    else:
        operand, product = common.pack(data, compressed), gram
        data.product_route = "mlx_interval_gram"
    common.charge(data)
    common.check(data, to_numpy(bench(product)(operand)))
