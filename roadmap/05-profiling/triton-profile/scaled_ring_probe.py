"""A block-scaled product with a pipelined K loop, checked and timed: python scaled_ring_probe.py <m> <bm> <bn> <bk> <stages> <threads>."""

import sys
from dataclasses import replace

import ml_dtypes
import numpy as np

import krn
from krn import Tiles, block, kernel, pipelined, zeros
from krn import types as T

from sweep import steady

RUN = 32


@kernel
def scaled_product(a, a_scales, w, w_scales, c, bm: int, bn: int, bk: int, stages: int):
    rows, cols = block.tile(bm, bn)
    acc = zeros(T.f32, bm, bn)
    for ks in pipelined(a.shape[1], bk, stages=stages):
        runs = (ks.start // bk).tile(bk // RUN)
        acc += a[rows, ks].scaled(a_scales[rows, runs]) @ w[cols, ks].scaled(w_scales[cols, runs]).transpose()
    c[rows, cols] = acc


m, bm, bn, bk, stages, threads = (int(x) for x in sys.argv[1:7])
device = next(d for d in krn.devices() if d.kind == "gpu")
rng = np.random.default_rng(0)
k = m
codes = lambda rows: rng.integers(-2, 3, size=(rows, k)).astype(ml_dtypes.float8_e4m3fn)
exponents = lambda rows: rng.integers(-2, 3, size=(rows, k // RUN))
a, w = codes(m), codes(m)
ea, ew = exponents(m), exponents(m)
scale = lambda e: (e + 127).astype(np.uint8).view(ml_dtypes.float8_e8m0fnu)
dec = lambda x, e: x.astype(np.float64) * np.repeat(np.exp2(e.astype(np.float64)), RUN, axis=1)
want = (dec(a, ea) @ dec(w, ew).T).astype(np.float32) if m <= 1024 else None
args = [krn.tensor(x, device=device) for x in (a, scale(ea), w, scale(ew))]
c = krn.zeros((m, m), dtype=T.f32, device=device)
launch = replace(Tiles(c.shape, (bm, bn)).blocks, threads=threads)
call = lambda: scaled_product[device](*args, c, bm, bn, bk, stages, launch=launch)
call()
if want is not None:
    np.testing.assert_array_equal(c.numpy(), want)
    print("exact")
us = steady(call, device.sync)
print(f"scaled {m} cubed {bm}x{bn} step {bk} stages {stages}: {us:9.1f} us  {2 * m**3 / us / 1e6:6.1f} TFLOPS")
for each in scaled_product.explain(*args, c, bm, bn, bk, stages).decisions:
    if "stages" in each[1] or "instruction" in each[1]:
        print("  ", each[1], "|", each[2][:150])


@kernel
def scaled_range(a, a_scales, w, w_scales, c, bm: int, bn: int, bk: int):
    rows, cols = block.tile(bm, bn)
    acc = zeros(T.f32, bm, bn)
    for step in range(a.shape[1] // bk):
        first = T.u32(step)
        ks, runs = first.tile(bk), first.tile(bk // RUN)
        acc += a[rows, ks].scaled(a_scales[rows, runs]) @ w[cols, ks].scaled(w_scales[cols, runs]).transpose()
    c[rows, cols] = acc


d = krn.zeros((m, m), dtype=T.f32, device=device)
scaled_range[device](*args, d, bm, bn, bk, launch=launch)
print("range form NaNs:", int(np.isnan(d.numpy()).sum()), "of", m * m, " pipelined form NaNs:", int(np.isnan(c.numpy()).sum()))
