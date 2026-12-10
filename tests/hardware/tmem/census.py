"""Shared by the tensor memory design probes: synchronized wall time, the tcgen05 operations a compiled kernel's PTX
holds (`mma.ts` for a product whose first operand is read from tensor memory, `ld.red` for a reducing read), and the
row each measured kernel logs."""

import logging
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import torch

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("tmem")
OPERATION = re.compile(r"tcgen05\.(\w+(?:\.red)?)")
TENSOR_OPERAND = re.compile(r"tcgen05\.mma\S*\s+\[[^\]]+\],\s*\[")


def seconds(work: Callable[[], None], reps: int = 20) -> float:
    work()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        work()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps


def census(ptx: str) -> dict[str, int]:
    counts = Counter()
    for line in ptx.splitlines():
        if found := OPERATION.search(line):
            name = found.group(1)
            counts["mma.ts" if name == "mma" and TENSOR_OPERAND.search(line) else name] += 1
    return dict(sorted(counts.items()))


@dataclass(frozen=True)
class Row:
    """One measured kernel: its floating point work, its seconds and the vendor's, whether it matched the reference."""

    name: str
    flops: float
    ours: float
    vendor: float
    correct: bool
    ptx: str

    def log(self) -> None:
        log.info(
            "%s correct=%s %.1f us %.1f TFLOP/s, vendor %.1f us %.1f TFLOP/s, tcgen05 %s",
            self.name,
            self.correct,
            self.ours * 1e6,
            self.flops / self.ours / 1e12,
            self.vendor * 1e6,
            self.flops / self.vendor / 1e12,
            census(self.ptx),
        )
