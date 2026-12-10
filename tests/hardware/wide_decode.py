"""The leaderboard's block-scaled decode (`tests/bench/common/py/block_operands.py`) of an MXFP8 vector of `n` elements
on a device, from random codes and scales so the host holds no float copy, its head and tail checked against NumPy.
Board 10's L1_094 died in this kernel on Grace at 100,000 by 32,768 elements.

argv: the device kind, the element count. Run from a tree's root with `PYTHONPATH=src:.`."""

import logging
import sys

import ml_dtypes
import numpy as np

import krn
from krn import T
from tests.bench.common.py.block_operands import FORMATS, decode

logging.basicConfig(level=logging.INFO, format="%(message)s")
place, n = sys.argv[1], int(sys.argv[2])
fmt = FORMATS["mxfp8"]
width = fmt.block[1]
rng = np.random.default_rng(1)
codes = rng.integers(0, 256, n, dtype=np.uint8)
codes[(codes & 0x7F) == 0x7F] = 0  # E4M3FN's NaN codes
scales = rng.integers(120, 135, -(-n // width), dtype=np.uint8).view(ml_dtypes.float8_e8m0fnu)
table = np.asarray(fmt.elem.table, np.float32)
head, tail = (
    table[codes[:8192]] * scales[np.arange(8192) // width].astype(np.float32),
    table[codes[-8192:]] * scales[np.arange(n - 8192, n) // width].astype(np.float32),
)
device = next(each for each in krn.devices() if each.kind == place)
buffers = [krn.tensor(x, device=device) for x in (codes, scales, table)]
del codes
out = krn.empty(n, dtype=T.f32, device=device)
logging.info("decode on %s over %d items", device.target.arch, n)
decode(*buffers, out, fmt.elem.bits, width, 1.0)  # the CPU runs a launch in the call
logging.info("decoded")
result = out.numpy()
logging.info(
    "head agrees: %s; tail agrees: %s", np.array_equal(result[:8192], head), np.array_equal(result[-8192:], tail)
)
