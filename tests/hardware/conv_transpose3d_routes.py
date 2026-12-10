"""Which body krn's transposed 3D convolution runs for L1_068 and L1_070 at batch 1, and where a warm call's 19 to 23 s
go on the GH200 (board 9; 0.17 s on the GB10 through cuDNN). The first call times each body that takes the problem and
`krn.lib.general` logs the times and the pick; then two warm calls, the second under cProfile."""

import cProfile
import io
import logging
import pstats
import time

import numpy as np

import krn
from krn.lib.convolution import Conv

PROBLEMS = {  # x and w shapes at batch 1, as tests/bench/L1_convolution/common.toml states them
    "L1_068": ((1, 32, 64, 64, 64), (32, 64, 3, 5, 5)),
    "L1_070": ((1, 48, 96, 96, 96), (48, 24, 3, 3, 3)),
}

logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s")
logging.getLogger("krn.lib.general").setLevel(logging.INFO)
log = logging.getLogger("routes")
log.setLevel(logging.INFO)
rng = np.random.default_rng(0)
device = next(d for d in krn.devices() if d.kind == "gpu")
log.info("ROUTES device %s", device)
conv = Conv(transposed=True)
for problem, (x_shape, w_shape) in PROBLEMS.items():
    for dtype in (np.float32, np.float16):
        x = krn.tensor(rng.uniform(-1, 1, x_shape).astype(dtype), device=device)
        w = krn.tensor(rng.uniform(-1, 1, w_shape).astype(dtype), device=device)
        name = f"{problem} {dtype.__name__}"
        for call in range(2):
            start = time.perf_counter()
            conv(x, w)
            device.sync()
            log.info("ROUTES %s call %d: %.3f s", name, call, time.perf_counter() - start)
        profile = cProfile.Profile()
        start = time.perf_counter()
        profile.runcall(conv, x, w)
        device.sync()
        text = io.StringIO()
        pstats.Stats(profile, stream=text).sort_stats("cumulative").print_stats(20)
        log.info("ROUTES %s profiled call: %.3f s\n%s", name, time.perf_counter() - start, text.getvalue())
