"""Steady time of the tiled product at schedules: python krn_time.py <type> <m> <tile_m,tile_n,step,stages,threads> ..."""

import sys
from dataclasses import replace

import numpy as np

import krn
from krn import Tiles
from krn import types as T

sys.path.insert(0, "../product-schedules")  # the sweep's kernel, from its own folder
from sweep import multiply, steady

name, m = sys.argv[1], int(sys.argv[2])
device = next(d for d in krn.devices() if d.kind == "gpu")
rng = np.random.default_rng(0)
a, b = (krn.tensor(rng.uniform(-1, 1, (m, m)).astype(np.float32), dtype=getattr(T, name), device=device) for _ in range(2))
c = krn.zeros((m, m), dtype=T.f32, device=device)
for schedule in sys.argv[3:]:
    tile_m, tile_n, step, stages, threads = (int(x) for x in schedule.split(","))
    launch = replace(Tiles(c.shape, (tile_m, tile_n)).blocks, threads=threads)
    call = lambda: multiply[device](a, b, c, tile_m, tile_n, step, stages, launch=launch)  # noqa: E731
    try:
        call()
    except Exception as error:  # noqa: BLE001
        print(f"{name} {m} {schedule}: {type(error).__name__}: {str(error)[:100]}")
        continue
    us = steady(call, device.sync)
    print(f"{name} {m} {schedule}: {us:8.1f} us  {2 * m**3 / us / 1e6:6.1f} TFLOPS")
