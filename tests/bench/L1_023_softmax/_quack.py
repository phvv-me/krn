from importlib import import_module

import torch
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        raise NamedRefusal("QuACK softmax requires a CUDA GPU")
    try:
        softmax = import_module("quack").softmax
    except ModuleNotFoundError as error:
        if error.name != "quack":
            raise
        raise NamedRefusal("Install quack-kernels in the CUDA benchmark environment") from error
    (values,) = data.inputs
    # QuACK reads a row in vectors of 128 bits (quack/softmax.py, `_get_tiled_copy`) and asserts the row fills them
    if values.shape[-1] % (vector := 16 // values.itemsize):
        raise NamedRefusal(
            f"QuACK softmax reads rows in vectors of {vector} {values.dtype}, and a row here holds {values.shape[-1]}"
        )
    x = hold(values, "cuda")
    data.check(to_numpy(bench(softmax)(x)))
