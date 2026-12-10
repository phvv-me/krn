"""Each of torch's attention backends alone at flash_attention's cells: the inputs and sampled oracle as kbench draws
them, the backend's result checked, then its steady time a call (synchronized, best of five batches). Its cuDNN
backend is what a cuDNN body of krn's attention would run, through the same library, on the same card.

argv: the calls a batch, then `<queries>:<type>` cells (`100000:float16`). Run from krn's root in the bench
environment with `PYTHONPATH=tests/bench/harness/src:src:.`."""

import logging
import sys
from pathlib import Path
from time import perf_counter

import torch
from kbench.common import Common
from kbench.data import Data
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from tests.bench.common.py.torch_attention import checked, tensors

logging.basicConfig(level=logging.INFO, format="%(message)s")
calls, *cells = sys.argv[1:]
common = Common.load(Path("tests/bench/flash_attention"))
BACKENDS = (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION)
logging.info("%s, %s", torch.cuda.get_device_name(), f"cuDNN {torch.backends.cudnn.version()}")
for cell in cells:
    queries, dtype = cell.split(":")
    data = Data(common, f"set:queries={queries},keys={queries}", dtype)
    q, k, v = tensors(data, target="cuda")
    for backend in BACKENDS:
        try:
            with sdpa_kernel(backend):
                checked(data, scaled_dot_product_attention(q, k, v))
                best = float("inf")
                for _ in range(5):
                    start = perf_counter()
                    for _ in range(int(calls)):
                        scaled_dot_product_attention(q, k, v)
                    torch.cuda.synchronize()
                    best = min(best, (perf_counter() - start) / int(calls))
        except (RuntimeError, AssertionError) as refused:
            logging.info("%s %s %s: %s", queries, dtype, backend.name, str(refused).splitlines()[0][:160])
            continue
        logging.info(
            "%s %s %s: %.1f us a call, %.0f TFLOP/s, largest error %s",
            queries,
            dtype,
            backend.name,
            best * 1e6,
            common.work.ops(data.sizes) / best / 1e12,
            data.last_error,
        )
