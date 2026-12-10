"""One tiled product through krn for Nsight Compute: python krn_launch.py <type> <m> <tile_m> <tile_n> <step> <stages> <threads>."""

import argparse
import sys
from dataclasses import replace

import numpy as np

import krn
from krn import Tiles
from krn import types as T

sys.path.insert(0, "../product-schedules")  # the sweep's kernel, from its own folder
from sweep import multiply

parser = argparse.ArgumentParser()
parser.add_argument("dtype")
parser.add_argument("sizes", nargs=6, type=int)
parser.add_argument("--dump-dir")
args = parser.parse_args()
if args.dump_dir is not None:
    krn.configure(**{"debug.keep": frozenset({"ptx", "sass"}), "debug.dump_dir": args.dump_dir})
name = args.dtype
m, tile_m, tile_n, step, stages, threads = args.sizes
device = next(d for d in krn.devices() if d.kind == "gpu")
rng = np.random.default_rng(0)
a, b = (krn.tensor(rng.uniform(-1, 1, (m, m)).astype(np.float32), dtype=getattr(T, name), device=device) for _ in range(2))
c = krn.zeros((m, m), dtype=T.f32, device=device)
launch = replace(Tiles(c.shape, (tile_m, tile_n)).blocks, threads=threads)
for _ in range(3):
    multiply[device](a, b, c, tile_m, tile_n, step, stages, launch=launch)
device.sync()
