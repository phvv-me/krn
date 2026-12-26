from time import perf_counter_ns

import numpy as np
from kbench.marker import preparation
from packed_rows import pack


@preparation
def padded_pack(data, device, values):
    """Charge the strip reshape and any physical block padding to packing."""
    start = perf_counter_ns()
    if values.ndim == 1:
        tail = -values.size % 64
        values = (np.pad(values, (0, tail)) if tail else values).reshape(-1, 64)
    if data.structure.startswith("bsr"):
        side = int(data.structure[3:])
        pads = tuple((0, -n % side) for n in values.shape)
        if any(size for _, size in pads):
            values = np.pad(values, pads)
    elapsed = perf_counter_ns() - start
    result = pack(data, device, values)
    data.pack_ns += elapsed
    return result
