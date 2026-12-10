from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Feature, lib


@setup
def check(data, bench, device):
    target = device.target
    if target.fp64_emulation:
        precision = "emulated"
    elif target.has(Feature.FLOAT64):
        precision = "exact"
    else:
        raise NamedRefusal(f"unsupported on {target.arch}: {target.no_float64}")
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    data.check(bench(lib.plan_matmul(a, b, precision=precision))().numpy())
