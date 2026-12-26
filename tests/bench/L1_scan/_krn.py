"""The scans in krn: `Tensor.cumprod` and `Tensor.cumsum`, the device scans, along rows and of an int32 vector."""

import numpy as np
from kbench import setup

import krn
from tests.bench.common.py.block_operands import measure, place_inputs
from tests.bench.L1_scan.common import mixed


def masked_cumsum(x, mask):
    return x.cumsum(1, where=mask >= 0.5)


def inclusive_and_exclusive(x):
    return x.cumsum(axis=0), x.cumsum(axis=0, exclusive=True)


@setup
def check(data, bench, device):
    if data.params["scan"] == "wrapped":
        (codes,) = data.inputs
        sums = bench(inclusive_and_exclusive)(krn.tensor(mixed(codes), device=device))
        data.check(np.stack([out.numpy() for out in sums], axis=1).astype(np.float64))
        return
    (x, *rest), unpack = place_inputs(data, device)
    match data.params["scan"]:
        case "cumprod":
            out = measure(bench, unpack, x.cumprod, 1)
        case "reverse":
            out = measure(bench, unpack, x.cumsum, 1, reverse=True)
        case "exclusive":
            out = measure(bench, unpack, x.cumsum, 1, exclusive=True)
        case "masked":
            out = measure(bench, unpack, masked_cumsum, x, *rest)
        case other:
            raise ValueError(f"unknown row scan {other!r}")
    data.check(out.numpy())
