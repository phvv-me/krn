import numpy as np
from scipy import special

from tests.bench.common.py.block_operands import prepare_inputs


def reference(x: np.ndarray, function: str) -> np.ndarray:
    values = x.astype(np.float64)
    if function == "frobenius":
        return np.asarray(np.linalg.norm(values, ord="fro"))
    if function in ("l1", "l2"):
        return np.asarray(np.linalg.norm(values, ord=1 if function == "l1" else 2, axis=-1))
    if function in ("layer", "rms"):
        centered = values - values.mean(axis=-1, keepdims=True) if function == "layer" else values
        return centered / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + 1e-5)
    return getattr(special, function)(values, axis=-1)


def prepare(dtype: str, inputs: tuple[np.ndarray, ...], *, function: str):
    (x,) = inputs
    output = int(np.prod(x.shape[:-1])) if function in ("l1", "l2") else x.size
    if function == "frobenius":
        output = 1
    decoded, operands, moved = prepare_inputs(dtype, inputs, output)
    return decoded, operands, moved + 8 * x.size
