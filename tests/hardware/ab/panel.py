"""One side's round of an A/B: every probe timed on one device in a fresh process, one JSON line a probe.

A probe's line holds the calls of a batch and each of BATCHES batches' microseconds a call, a batch lasting at least
BATCH_SECONDS and closed by a synchronize, after WARM_CALLS calls. The probes are the board's floor calls at their
smallest sizes and the same calls at bandwidth and compute sizes.

argv: the JSON-lines file, the device's name, the side, the round, and the device kind (gpu, cpu).
"""

import json
import logging
import platform
import sys
import time
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path

import numpy as np

import krn
from krn import T, Vector, items, kernel, la, lib, math
from krn.hw.devices import Sensors
from krn.lib import maps
from krn.runtime.host import Device

BATCHES = 7
BATCH_SECONDS = 2e-3
WARM_CALLS = 200  # past a held function's rest (`krn.lib.held`), so each side times its settled call
# (vector length, rows, columns, product side), the floor's sizes first
SIZES = ((1, 4, 8, 4), (1 << 20, 1024, 1024, 256), (1 << 24, 4096, 4096, 1024))

type Probe = Callable[[], krn.Tensor | None]


@kernel
def vector_add[E: T.fp](a: Vector[E], b: Vector[E], out: Vector[E]) -> None:
    for i in items(a):
        out[i] = (a[i].to(T.f32) + b[i].to(T.f32)).to(out.dtype)


def main(path: Path, name: str, side: str, round_: int, kind: str) -> None:
    device = next(each for each in krn.devices() if each.kind == kind)
    with path.open("a") as rows:
        for label, probe in probes(device).items():
            calls, us, clock = timed(probe, device)
            line = {"device": name, "side": side, "round": round_, "probe": label, "calls": calls, "us": us}
            clocks = {"clock_mhz": clock.clock_mhz, "max_clock_mhz": clock.max_clock_mhz}
            rows.write(json.dumps(line | clocks | {"host": platform.node()}) + "\n")
            logging.info("%s %s %d %-28s %10.2f us", name, side, round_, label, min(us))


def probes(device: Device) -> Mapping[str, Probe]:
    """Each probe by its label, built on `device` once, so that a call times the call alone."""
    rng = np.random.default_rng(0)

    def values(*shape: int) -> np.ndarray:
        """Uniform values in [-1, 1): dtype float32, shape `shape`."""
        return rng.uniform(-1, 1, shape).astype(np.float32)

    found: dict[str, Probe] = {}
    for length, height, width, product in SIZES:
        vector, rows = krn.tensor(values(length), device=device), krn.tensor(values(height, width), device=device)
        left, right = (
            krn.tensor(values(product, product), device=device),
            krn.tensor(values(product, product), device=device),
        )
        column, out = krn.tensor(values(product, 1), device=device), krn.empty(length, dtype=T.f32, device=device)
        plan = lib.plan_matmul(left, right, out=krn.empty((product, product), dtype=T.f32, device=device))
        found |= {
            f"vector_add {length}": partial(vector_add, vector, vector, out),
            f"each cos {length}": partial(maps.each, vector, out, fn=math.cos, acc=T.f32),
            f"softmax {height}x{width}": partial(la.softmax, rows),
            f"layer norm {height}x{width}": partial(
                la.normalize, rows, 1, center=math.mean, scale=partial(math.rms, eps=1e-5)
            ),
            f"sum {height}x{width}": partial(rows.sum, axis=1),
            f"cumsum {length}": partial(vector.cumsum, axis=0),
            f"matmul plan {product}": plan,
            f"matmul {product} @ {product}x1": partial(lib.matmul, left, column),
        }
    return found


def timed(probe: Probe, device: Device) -> tuple[int, list[float], Sensors]:
    """A probe timed in batches of BATCH_SECONDS: their calls, microseconds a call and the GPU's clock.

    The clock is time-weighted over the batches on an Apple GPU and read after them elsewhere: a GPU whose clock follows
    its load times a probe at whatever clock the process's earlier work left (anatomy.md#anatomy-ab)."""
    for _ in range(WARM_CALLS):
        probe()
    device.sync()
    calls = 1
    while min(_batch(probe, calls, device) for _ in range(3)) < BATCH_SECONDS:  # one hiccup must not stop it
        calls *= 2
    times: list[float] = []
    clock = device.adapter.during(
        lambda: times.extend(_batch(probe, calls, device) * 1e6 / calls for _ in range(BATCHES))
    )
    return calls, times, clock


def _batch(probe: Probe, calls: int, device: Device) -> float:
    start = time.perf_counter()
    for _ in range(calls):
        probe()
    device.sync()
    return time.perf_counter() - start


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
