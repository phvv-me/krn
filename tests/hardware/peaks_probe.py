"""A device's sustained peaks through its vendor libraries, the denominators of a board row's speed of light: the copy
of a large buffer (bytes read plus written, decimal GB/s) and the square product of each float type (TFLOP/s), the
best of several timed rounds. Runs on CUDA or MPS through torch; `python peaks_probe.py <out.json>`."""

import json
import logging
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("peaks")
ROUNDS = 5
TYPES = {"float32": torch.float32, "tf32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


class Probe:
    """The device torch reaches first, CUDA before MPS, named as the board rows name it."""

    def __init__(self) -> None:
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "mps")
        if self.cuda:
            major, minor = torch.cuda.get_device_capability()
            self.name, self.capability = torch.cuda.get_device_name(), f"sm_{major}{minor}"
        else:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
            self.name, self.capability = chip.stdout.strip(), "mps"

    def bandwidth(self) -> dict[str, float | str | int]:
        elements = 2**28  # 1 GiB of float32 each way
        source = torch.ones(elements, device=self.device)
        target = torch.empty_like(source)
        seconds = self.best_seconds(lambda: target.copy_(source), 10)
        return self.row("bandwidth_gbs", "bytes", 2 * source.nbytes / seconds / 1e9, elements)

    def best_seconds(self, work: Callable[[], None], reps: int) -> float:
        """The least mean time of one call over `ROUNDS` rounds of `reps` calls, after one warm round."""
        work()
        self.sync()
        times = []
        for _ in range(ROUNDS):
            start = time.perf_counter()
            for _ in range(reps):
                work()
            self.sync()
            times.append((time.perf_counter() - start) / reps)
        return min(times)

    def product(self, kind: str) -> dict[str, float | str | int]:
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = kind == "tf32"
        n = 8192
        a, b = (torch.randn(n, n, device=self.device, dtype=TYPES[kind]) for _ in range(2))
        seconds = self.best_seconds(lambda: torch.mm(a, b), 5)
        return self.row("matmul_tflops", kind, 2 * n**3 / seconds / 1e12, n)

    def row(self, quantity: str, dtype: str, rate: float, size: int) -> dict[str, float | str | int]:
        log.info("%s %s %s: %.1f at %d", self.name, quantity, dtype, rate, size)
        return {
            "machine": self.name,
            "capability": self.capability,
            "quantity": quantity,
            "dtype": dtype,
            "value": rate,
            "size": size,
            "rounds": ROUNDS,
            "torch": torch.__version__,
        }

    def sync(self) -> None:
        (torch.cuda.synchronize if self.cuda else torch.mps.synchronize)()


def main() -> None:
    probe = Probe()
    kinds = [kind for kind in TYPES if probe.cuda or kind != "tf32"]
    rows = [probe.bandwidth(), *(probe.product(kind) for kind in kinds)]
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
