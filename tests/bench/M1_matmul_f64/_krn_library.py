"""KernelBench level 1, problem 1 in float64, in krn: the square product as the host call `lib.matmul(a, b,
precision="emulated")` on device tensors. cuBLASLt runs it with FP64 fixed-point emulation on NVIDIA Ampere and newer
GPUs. On any other device krn refuses the emulated product by name (TargetError, asserted here), and the row is
unsupported, never a pass."""

from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import lib
from krn.errors import TargetError


def matmul(a, b):
    return lib.matmul(a, b, precision="emulated")


@setup
def check(data, bench, device):
    a, b = data.inputs
    x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
    if device.target.vendor != "nv":
        try:
            matmul(x, y)
        except TargetError as error:
            raise NamedRefusal(
                f"unsupported on {device.target.arch}: krn refuses the emulated product: {error}"
            ) from error
        raise AssertionError(f"the emulated product ran on {device}, which has no FP64 emulation")
    data.check(bench(matmul)(x, y).numpy())
