"""The block-scaled product in the range form, timed: python rangeprobe.py <m> <bm> <bn> <bk> <threads>."""

import sys
from dataclasses import replace

import ml_dtypes
import numpy as np

import krn
from krn import Tiles, block, kernel, zeros
from krn import types as T

from sweep import steady

RUN = 32


@kernel
def scaled_range(a, a_scales, w, w_scales, c, bm: int, bn: int, bk: int):
    rows, cols = block.tile(bm, bn)
    acc = zeros(T.f32, bm, bn)
    for step in range(a.shape[1] // bk):
        first = T.u32(step)
        ks, runs = first.tile(bk), first.tile(bk // RUN)
        acc += a[rows, ks].scaled(a_scales[rows, runs]) @ w[cols, ks].scaled(w_scales[cols, runs]).transpose()
    c[rows, cols] = acc


m, bm, bn, bk, threads = (int(x) for x in sys.argv[1:6])
device = next(d for d in krn.devices() if d.kind == "gpu")
rng = np.random.default_rng(0)
codes = lambda rows: rng.integers(-2, 3, size=(rows, m)).astype(ml_dtypes.float8_e4m3fn)
scales = lambda rows: (rng.integers(-2, 3, size=(rows, m // RUN)) + 127).astype(np.uint8).view(ml_dtypes.float8_e8m0fnu)
args = [krn.tensor(x, device=device) for x in (codes(m), scales(m), codes(m), scales(m))]
c = krn.zeros((m, m), dtype=T.f32, device=device)
launch = replace(Tiles(c.shape, (bm, bn)).blocks, threads=threads)
call = lambda: scaled_range[device](*args, c, bm, bn, bk, launch=launch)
call()
us = steady(call, device.sync)
print(f"scaled {m} cubed {bm}x{bn} step {bk} threads {threads}: {us:9.1f} us  {2 * m**3 / us / 1e6:6.1f} TFLOPS")
