"""What the plan of the library's row scan costs on a device: the lanes of a block and how a row is cut into chunks.

`krn.lib.tensor_scan.row_scan` scans a row in one block of up to `SCAN_WIDEST` lanes, each lane four values a step,
and cuts a row into chunks over several blocks while the rows are fewer than `ROW_BLOCKS`. On the Hopper its reverse
cumsum of 10,000 rows of 10,000 float32 took 2.9 times the compiler's declared `cumsum(1)`, which scans the same row
in a block of 128 lanes, and at 1,000 by 1,000 it was the faster of the two. This times the reverse cumsum, not held,
for each shape, element type and value of the module's constants named, and logs the steady time, the device's busy
time, the launches and the largest error against NumPy in float64 over the largest value.

argv: the device kind (`gpu`, `cpu`), the constants of `krn.lib.tensor_scan` to set as `NAME=1,2` (every combination
is timed), then the shapes as `rows,length`. Run from a tree's root with `PYTHONPATH=src:.`."""

import logging
import sys
from itertools import product

import numpy as np

import krn
from krn.lib import tensor_scan
from krn.profile import profile_call

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("scan-plan")
CALLS = {False: 200, True: 20}  # the calls a batch, fewer past a hundred million elements
rng = np.random.default_rng(7)


def main() -> None:
    kind, *rest = sys.argv[1:]
    device = next(each for each in krn.devices() if each.kind == kind)
    settings = {name: values.split(",") for name, values in (each.split("=") for each in rest if "=" in each)}
    for shape in (each for each in rest if "=" not in each):
        rows, length = map(int, shape.split(","))
        values = rng.uniform(-1, 1, (rows, length)).astype(np.float32)
        expected = np.flip(np.cumsum(np.flip(values, 1), 1, dtype=np.float64), 1)
        for element in (np.float32, np.float16):
            x = krn.tensor(values.astype(element), device=device)
            for chosen in product(*settings.values()):
                for name, value in zip(settings, chosen, strict=True):
                    setattr(tensor_scan, name, int(value))
                plan = " ".join(f"{name}={value}" for name, value in zip(settings, chosen, strict=True))
                timed(x, expected, f"{shape} {np.dtype(element).name} {plan}")


def timed(x: krn.Tensor, expected: np.ndarray, label: str) -> None:
    """Log one plan's time and error for the reverse cumsum of `x`."""

    def run() -> krn.Tensor:
        return tensor_scan.row_scan(x, x.dtype, reverse=True)

    error = np.abs(run().numpy().astype(np.float64) - expected).max() / np.abs(expected).max()
    profile = profile_call(run, device=x.device, label=label, calls=CALLS[expected.size >= 10**8])
    launches = ", ".join(f"{kernel.name} {kernel.us:.1f} us x{kernel.per_call:.0f}" for kernel in profile.kernels)
    log.info(
        "%s: %.1f us a call, device %s us, %s; error %.1e",
        label,
        profile.steady.min_us,
        "-" if profile.device_us is None else f"{profile.device_us:.1f}",
        launches or "no device records",
        error,
    )


if __name__ == "__main__":
    main()
