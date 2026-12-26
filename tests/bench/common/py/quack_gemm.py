"""Select a QuACK entry point before timing."""

from functools import partial
from importlib import import_module

import torch
from kbench.marker import preparation
from kbench.plugin import NamedRefusal


@preparation
def gemm_for(data, *, symmetric=False):
    if data.inputs[0].dtype.name not in ("float16", "bfloat16"):
        raise NamedRefusal("QuACK requires FP16 or BF16 inputs")
    try:
        interface = import_module("quack.gemm_interface")
    except ModuleNotFoundError as exc:
        if exc.name != "quack":
            raise
        raise NamedRefusal("QuACK requires the krn-cute environment") from exc
    major = torch.cuda.get_device_capability()[0]
    if major < 9:
        raise NamedRefusal(f"QuACK implements no GEMM for SM{major}x")
    if symmetric:
        return interface.gemm_symmetric
    if not any(c.kwargs["config"].device_capacity == major for c in interface.gemm_tuned.configs):
        raise NamedRefusal(f"QuACK has no autotuning candidates for SM{major}x")
    return partial(interface.gemm, tuned=True)
