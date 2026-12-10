"""Peak resident memory after each step of the leaderboard's krn check of L1_059, at the batches given, on a CUDA card:
`python -m tests.hardware.check_memory <batch>...` from the krn tree, with the bench harness on the path."""

import logging
import resource
import sys
from pathlib import Path

from kbench.common import Common
from kbench.data import Data

import krn
from krn.lib.convolution import Conv
from krn.profile.providers.nv.bindings import driver

from ..bench.common.py.block_operands import place_inputs
from ..bench.L1_convolution.common import geometry

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("conv-memory")
PROBLEM = "L1_059_conv3d_asymmetric_input_square_kernel"


def peak() -> str:
    host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9
    return f"{host:6.2f} GB host peak, {device_used():6.2f} GB device used"


def device_used() -> float:
    _, free, total = driver.cuMemGetInfo()
    return (total - free) / 1e9


def main() -> None:
    common = Common.load(Path("tests/bench/L1_convolution"), PROBLEM)
    device = krn.device()
    for batch in map(int, sys.argv[1:]):
        steps = {"start": peak()}
        data = Data(common, f"set:batch={batch}")
        steps["inputs and oracle"] = peak()
        (x, w), _ = place_inputs(data, device)
        steps["inputs on the device"] = peak()
        _, stride, padding, dilation, extra, groups, transposed = geometry(x, w, data.params)
        conv = Conv(
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            transposed=transposed,
            output_padding=extra,
        )
        out = conv(x, w)
        device.sync()
        steps["convolution"] = peak()
        host = out.numpy()
        steps["output to the host"] = peak()
        data.check(host)
        steps["check"] = peak()
        sizes = {
            "inputs": sum(a.nbytes for a in data.inputs) / 1e9,
            "oracle": data.expected.nbytes / 1e9 if data.expected is not None else 0.0,
            "output": host.nbytes / 1e9,
        }
        log.info(
            "batch %d on %s, arrays %s GB (oracle %s)",
            batch,
            device,
            {k: round(v, 2) for k, v in sizes.items()},
            None if data.expected is None else data.expected.dtype,
        )
        for name, value in steps.items():
            log.info("  %-22s %s", name, value)
        del data, x, w, out, host


if __name__ == "__main__":
    main()
