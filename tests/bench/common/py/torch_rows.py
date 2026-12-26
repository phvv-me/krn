"""Upload compressed torch buffers and record their physical size."""

from time import perf_counter_ns

import torch
from kbench.marker import preparation
from kbench.tensors import hold

from tests.bench.common.py.array_rows import arrays


@preparation
def compressed(data, matrix):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    source, rows, count, size, side = arrays(data.structure, matrix)
    buffers = tuple(None if x is None else hold(x, "cuda") for x in source)
    torch.cuda.synchronize()
    data.pack_ns = perf_counter_ns() - start
    if buffers[-1] is None or buffers[-1].element_size() != matrix.itemsize:
        raise ValueError("Packed values changed precision")
    data.storage_bytes = sum(x.nbytes for x in buffers if x is not None)
    data.metadata_bytes = data.storage_bytes - buffers[-1].nbytes
    return (*buffers, rows, count, size, side)
