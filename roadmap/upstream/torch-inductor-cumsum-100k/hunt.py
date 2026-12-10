"""How often a max-autotune compiled cumsum of 100000 float32 values is wrong, in fresh processes that share one empty
Inductor cache and in fresh processes that use the cache folder the job was given (TORCHINDUCTOR_CACHE_DIR as set, a
copy seeded from earlier jobs). Each process logs its first and second call's error and the autotuned configurations
Inductor kept (`*.best_config`) in its cache. Run as `python hunt.py <processes>`."""

import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

LENGTH = 100_000
WRONG = 1.0  # an error above this is a wrong prefix sum (a right one errs by about 0.01 at this length)
logging.basicConfig(level=logging.INFO, format="%(message)s")


def _scan(x: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x, dim=0)


def _child(label: str) -> None:
    compiled = torch.compile(_scan, mode="max-autotune-no-cudagraphs", dynamic=False)
    x = torch.rand(LENGTH, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    exact = torch.cumsum(x.double(), dim=0)
    first, second = ((compiled(x).double() - exact).abs().max().item() for _ in range(2))
    configs = sorted(
        f"{path.parent.name[:8]}/{path.stem[:12]}:{path.read_text().strip()}"
        for path in Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).rglob("*.best_config")
    )
    verdict = "WRONG" if max(first, second) > WRONG else "right"
    logging.info("%s %s: first %.3g, second %.3g; best configs %s", label, verdict, first, second, configs)


def _arm(label: str, cache: str, processes: int) -> None:
    environment = {**os.environ, "TORCHINDUCTOR_CACHE_DIR": cache}
    for index in range(processes):
        subprocess.run([sys.executable, __file__, "child", f"{label} {index}"], env=environment, check=True)


if sys.argv[1] == "child":
    _child(sys.argv[2])
else:
    logging.info("torch %s, %s", torch.__version__, torch.cuda.get_device_name())
    with tempfile.TemporaryDirectory() as empty:
        _arm("empty cache", empty, int(sys.argv[1]))
    _arm("job cache", os.environ.get("TORCHINDUCTOR_CACHE_DIR", tempfile.mkdtemp()), int(sys.argv[1]))
