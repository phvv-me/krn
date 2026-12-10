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
    scratch_bytes = (2 if narrow else 4) * (a.size + b.size)
    traffic = sum(x.codes.nbytes + x.scales.nbytes for x in packed) + 2 * scratch_bytes + 4 * a.shape[0] * b.shape[1]
    if fmt.tensor_scale is not None:
        traffic += 8
    return (decoded[0], decoded[1].T), (*packed, narrow), traffic
