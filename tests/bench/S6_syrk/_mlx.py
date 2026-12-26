import mlx.core as mx
from kbench import setup
from kbench.mlx import to_numpy

from tests.bench.common.py.gram_rows import bands, merge
from tests.bench.common.py.mlx_rows import compressed

from . import common


def gram(packed):
    x, ids, unit = bands(packed)
    rows = x.astype(mx.float32)
    out = merge(rows @ rows.swapaxes(1, 2), ids, unit)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    packed = common.pack(data, compressed)
    data.product_route = "mlx_interval_gram"
    common.charge(data)
    common.check(data, to_numpy(bench(gram)(packed)))
