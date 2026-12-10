import math

import ml_dtypes
import numpy as np


def prepare(dtype: str, inputs: tuple[np.ndarray, ...]):
    """Scale each row of A and each column of B independently along K, including a partial last block."""
    from tests.bench.common.py.block_operands import FORMATS, encode

    fmt = FORMATS[dtype]
    a, b = inputs
    k = a.shape[1]
    width = fmt.block[1]
    tail = -k % width
    panels = (a, b.T)
    decoded = []
    packed = []
    for panel in panels:
        padded = np.pad(panel, ((0, 0), (0, tail))) if tail else panel
        values, operand = encode(padded, fmt)
        decoded.append(values[:, :k])
        packed.append(operand)
    # E8M0 scaling preserves the lane significand. Use BF16 when the full code range at every scale
    # fits its normal range. NVFP4's arbitrary tensor factor needs FP32 to preserve decoded values.
    magnitudes = np.abs(packed[0].table)
    finite = magnitudes[np.isfinite(magnitudes) & (magnitudes > 0)].astype(np.float64)
    limits = ml_dtypes.finfo(ml_dtypes.bfloat16)
    narrow = fmt.tensor_scale is None and all(
        float(np.min(x.scales.astype(np.float32), initial=1)) * finite.min() >= float(limits.tiny)
        and float(np.max(x.scales.astype(np.float32), initial=1)) * finite.max() <= float(limits.max)
        for x in packed
    )
    operands = (*packed, narrow)
    return (decoded[0], decoded[1].T), operands, traffic(operands, a.shape, b.shape, native=False)


def traffic(operands, left_shape: tuple[int, int], right_shape: tuple[int, int], *, native: bool) -> int:
    """The bytes a timed call of the product moves on its route, each array once: the packed codes and scales read,
    the panels its unpackers write and its product reads, and the float32 output. A native route's panels hold one
    byte a code (k padded to the block), a decoded route's bf16 or float32 values (`narrow`); NVFP4's tensor scales
    are launch arguments, not memory. `prepare` counts the decoded route, which every device can take, and
    `block_products.product_plan` the route the device takes."""
    a, b, narrow = operands
    moved = sum(x.codes.nbytes + x.scales.nbytes for x in (a, b)) + 4 * left_shape[0] * right_shape[1]
    if native:
        return moved + 2 * sum(8 * x.codes.nbytes // x.bits for x in (a, b))
    return moved + 2 * (2 if narrow else 4) * (math.prod(left_shape) + math.prod(right_shape))
