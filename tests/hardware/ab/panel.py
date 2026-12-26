"""Measure fresh invocation, hot latency and completed batches for one side of a train."""

import json
import logging
import platform
import statistics
import sys
import time
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path

import numpy as np

import krn
from krn import T, Vector, items, kernel, la, math
from krn.hw.devices import Sensors
from krn.ops import maps
from krn.runtime.host import Device

BATCHES = 12
BATCH_SECONDS = 0.010
MAX_CALLS = 16_384
WARM_CALLS = 200
SIZES = ((1, 4, 8, 4), (1 << 20, 1024, 1024, 256), (1 << 24, 4096, 4096, 1024))

type Probe = Callable[[], krn.Tensor | None]


@kernel
def vector_add[E: T.fp](a: Vector[E], b: Vector[E], out: Vector[E]) -> None:
    for i in items(a):
        out[i] = a[i].to(T.f32) + b[i].to(T.f32)


def main(path: Path, name: str, side: str, round_: int, kind: str) -> None:
    device = next(each for each in krn.devices() if each.kind == kind)
    with path.open("a") as rows:
        for label, probe in probes(device).items():
            device.sync()
            first = _batch(probe, 1, device)
            calls, us, clock = timed(probe, device)
            hot = [_batch(probe, 1, device) * 1e9 for _ in range(25)]
            line = {"device": name, "side": side, "round": round_, "probe": label, "calls": calls, "us": us}
            line.update(
                protocol="ab-10ms-v1",
                first_invocation_ns=first * 1e9,
                hot_median_ns=statistics.median(hot),
                completed_calls=len(us) * calls,
                calls_per_second=1e6 / statistics.mean(us),
            )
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
        plan = la.plan_matmul(left, right, out=krn.empty((product, product), dtype=T.f32, device=device))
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
            f"matmul {product} @ {product}x1": partial(la.matmul, left, column),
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
    while calls < MAX_CALLS and min(_batch(probe, calls, device) for _ in range(3)) < BATCH_SECONDS:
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
