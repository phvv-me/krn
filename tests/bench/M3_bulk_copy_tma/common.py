"""Correctness folder M3 (bulk copy and TMA): the input's integer parts, copied, in int64 NumPy arithmetic."""

from math import prod

import numpy as np

DESCRIPTOR_TILE = (4, 256)


def descriptor_words(values: np.ndarray) -> np.ndarray:
    """Pad the Helion input to whole descriptor boxes, each four rows of 256 int32 words."""
    words = np.floor(values).astype(np.int32).ravel()
    return np.pad(words, (0, -words.size % prod(DESCRIPTOR_TILE))).reshape(-1, DESCRIPTOR_TILE[1])


def reference(values: np.ndarray) -> np.ndarray:
    """A direct copy of each value's integer part, as int64."""
    return np.floor(values).astype(np.int64).reshape(-1)


def require_tma() -> None:
    """Admit the descriptor comparison only where the device has the Tensor Memory Accelerator."""
    import torch
    from kbench.plugin import NamedRefusal

    if torch.version.cuda is None or not torch.cuda.is_available():
        raise NamedRefusal("tensor-descriptor bulk copy requires an NVIDIA CUDA device with SM90 or newer")
    major, minor = torch.cuda.get_device_capability()
    if major < 9:
        raise NamedRefusal(f"tensor-descriptor bulk copy requires SM90 or newer, this device is SM{major}{minor}")


def prepare(dtype, inputs):
    from tests.bench.common.py.block_operands import prepare_decoded

    n = inputs[0].size
    decoded, operands, moved = prepare_decoded(dtype, inputs, n)
    return decoded, operands, moved + 8 * ((n + 255) // 256) * 256
