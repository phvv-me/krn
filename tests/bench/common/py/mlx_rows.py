"""Upload compressed MLX buffers and record their physical size."""

from time import perf_counter_ns

import mlx.core as mx
from kbench.marker import preparation
from kbench.mlx import hold

from tests.bench.common.py.array_rows import arrays


@preparation
def compressed(data, matrix):
    mx.synchronize()
    start = perf_counter_ns()
    source, rows, count, size, side = arrays(data.structure, matrix)
    buffers = tuple(hold(a) if a is not None else None for a in source)
    mx.eval(*(x for x in buffers if x is not None))
    mx.synchronize()
    data.pack_ns = perf_counter_ns() - start
    data.storage_bytes = sum(x.nbytes for x in buffers if x is not None)
    data.metadata_bytes = data.storage_bytes - buffers[-1].nbytes
    return (*buffers, rows, count, size, side)
