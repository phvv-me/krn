"""Measure what no driver reports of a device, and write `src/krn/hw/pace_table.py` from the rows of every device.

`python pace.py measure <out.json>` adds a row for each GPU of this machine, a minute each on an idle device. Run it a
few times: the best reading of each figure stays, since a governor slows the clocks of a device that waits.
`python pace.py write <rows.json>...` writes the table; a later file replaces an architecture's earlier row."""

import json
import logging
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from cyclopts import App

import krn
from krn import Blocks, Matrix, T, Vector, block, items, kernel, math, target, warp
from krn._internals.il.passes import chunks
from krn.facts.targets import CPU
from krn.hw.pace_table import SIZES as KIB
from krn.runtime.api import Device
from krn.types import f16, f32, u32

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("pace")

type Row = dict[str, int | float | list[float]]

BEST: Mapping[str, Callable[[float, float], float]] = {
    "units": max,
    "launch": min,
    "queue": min,
    "chain": min,
    "issue": max,
    "work": min,
    "read": min,
    "unit": max,
    "device": max,
}

SIZES = tuple(size << 10 for size in KIB)
THREADS = 1024
WARPS = 16
ROW = 1 << 20
RUN = 8
HOPS = 128
STRIDE = 64
STEADY = 6e-3
QUEUED = 20e-3
TABLE = Path(__file__).parents[3] / "src/krn/hw/pace_table.py"
HEADER = '''\
"""What `krn.hw.pace` reads, written by `tests/hardware/heuristics/pace.py` from its own timings and never by hand.

A row is the units of the device, us a launch adds, us the host takes to queue one, ns an instruction takes that waits
for the one before, the warp instructions a unit issues a ns, ns a block takes for an elementwise operation on a value
of a row, then ns a dependent read takes, GB/s a unit streams and GB/s the device streams, each over the last of
`SIZES`, in KiB."""

from collections.abc import Mapping

type Curve = tuple[float, ...]

MEASURED: Mapping[str, tuple[int, float, float, float, float, float, Curve, Curve, Curve]] = {
'''

app = App(help=__doc__)


@kernel
def spin(out: Vector[f32], rounds: u32) -> None:
    """Work long enough for the host to queue what follows."""
    x = out[0]
    for _ in range(rounds):
        x = x * 0.999 + 1.0
    out[0] = x


@kernel
def multiply(out: Vector[f32], rounds: u32, chains: int) -> None:
    """Each thread runs `HOPS` multiply-adds a round, written out, in `chains` chains that take turns."""
    rank = block.index().x * target.warp_size + warp.lane()
    xs = [out[rank] + f32(j) for j in range(chains)]
    for _ in range(rounds):
        for _link in [j for j in range(HOPS // chains)]:
            xs = [math.fma(x, f32(0.999), f32(1.0)) for x in xs]
    out[rank] = sum(xs)


@kernel
def centered(x: Matrix[f16], out: Matrix[f16]) -> None:
    """Each row less its mean, over its root mean square: three elementwise operations a value."""
    for row in items(len(x)):
        moved = x[row, :] - x[row, :].mean()
        out[row, :] = moved * math.rsqrt((moved * moved).mean() + 1e-5)


@kernel
def touch(out: Vector[f32]) -> None:
    out[block.index().x] += 1.0


@kernel
def chase(following: Vector[u32], out: Vector[u32], hops: u32) -> None:
    at = out[0]
    for _ in range(hops):
        at = following[at]
    out[0] = at


@kernel
def stream(x: Vector[f32], out: Vector[f32], span: u32, rounds: u32, threads: int, adjacent: bool) -> None:
    """Each block reads its `span` elements `rounds` times. A thread takes `RUN` a step, `adjacent` or a block apart."""
    first, rank = block.index().x * span, warp.index() * target.warp_size + warp.lane()
    start, apart = (first + rank * u32(RUN), 1) if adjacent else (first + rank, threads)
    total = f32(0)
    for _ in range(rounds):
        for at in range(0, span, u32(threads * RUN)):
            for j in range(RUN):
                total += x[start + at + u32(j * apart)]
    out[block.index().x * u32(threads) + rank] = total


def least(device: Device, run: Callable[[], None], times: int = 5) -> float:
    """The fewest seconds `run` and the wait for its end take."""

    def once() -> float:
        start = perf_counter()
        run()
        device.sync()
        return perf_counter() - start

    return min(once() for _ in range(times))


def slope(device: Device, run: Callable[[int], None]) -> float:
    """Seconds a round takes, from two counts of rounds that both outlast the rise of the clock."""
    rounds = 1
    while least(device, partial(run, rounds), 2) < STEADY:
        rounds *= 2
    return (least(device, partial(run, 3 * rounds)) - least(device, partial(run, rounds))) / (2 * rounds)


def launched(device: Device) -> float:
    """Microseconds a launch of 64 blocks adds behind another whose result it reads."""
    cell, rounds = krn.zeros((STRIDE,), dtype=T.f32, device=device), 1 << 16

    def queue(count: int) -> None:
        spin(cell, rounds, launch=Blocks(1, threads=1))
        for _ in range(count):
            touch(cell, launch=Blocks(STRIDE, threads=1))

    queue(4)
    while least(device, partial(queue, 0), 3) < QUEUED:
        rounds *= 2
    return (least(device, partial(queue, 900), 7) - least(device, partial(queue, 100), 7)) / 800 * 1e6


def queued(device: Device) -> float:
    """Microseconds the host takes to queue a launch, while the device runs the ones before."""
    cell, count = krn.zeros((STRIDE,), dtype=T.f32, device=device), 200

    def once() -> float:
        device.sync()
        start = perf_counter()
        for _ in range(count):
            touch(cell, launch=Blocks(STRIDE, threads=1))
        return perf_counter() - start

    return min(once() for _ in range(15)) / count * 1e6


def computed(device: Device, blocks: int, chains: int) -> float:
    """Nanoseconds between two multiply-adds of a warp in each of `blocks` blocks, whose `chains` chains take turns."""
    out = krn.zeros((blocks * device.target.warp_size,), dtype=T.f32, device=device)
    launch = Blocks(blocks, threads=device.target.warp_size)
    return slope(device, lambda n: multiply(out, n, chains, launch=launch)) / HOPS * 1e9


def waited(device: Device, nbytes: int) -> float:
    """Nanoseconds a read takes whose address the read before gave, on a random ring of `nbytes`."""
    order = np.random.default_rng(0).permutation(nbytes // 4 // STRIDE).astype(np.uint32) * STRIDE
    following = np.zeros(nbytes // 4, np.uint32)
    following[order] = np.roll(order, -1)
    ring, at = krn.tensor(following, device=device), krn.zeros((1,), dtype=T.u32, device=device)
    return slope(device, lambda n: chase(ring, at, n * HOPS, launch=Blocks(1, threads=1))) / HOPS * 1e9


def worked(device: Device) -> float:
    """Nanoseconds a block of 512 threads takes for one elementwise operation on a value of a float16 row.

    The compiler's own cut of long rows is off meanwhile, since it reads this number."""
    x, out = (krn.ones((1, ROW), dtype=T.f16, device=device) for _ in range(2))

    def walk(rounds: int) -> None:
        for _ in range(rounds):
            centered(x, out, launch=Blocks(1, threads=THREADS // 2))

    counted, chunks.chunk_count = chunks.chunk_count, lambda *_: 1
    try:
        return slope(device, walk) / (ROW * 3) * 1e9
    finally:
        chunks.chunk_count = counted


def streamed(device: Device, nbytes: int, blocks: int) -> float:
    """GB/s that `blocks` blocks read together, each its own part of `nbytes`, in the faster of two orders.

    An M5 Ultra reads its caches at 2.2 TB/s a block's width apart and at 1.5 side by side, and its memory at 0.4 and
    1.1 (2026-12-23)."""
    span = nbytes // 4 // blocks // (THREADS * RUN) * (THREADS * RUN)
    x = krn.zeros((blocks * span,), dtype=T.f32, device=device)
    out = krn.zeros((blocks * THREADS,), dtype=T.f32, device=device)
    launch = Blocks(blocks, threads=THREADS)

    def read(rounds: int, *, adjacent: bool) -> None:
        stream(x, out, span, rounds, THREADS, adjacent, launch=launch)

    took = min(slope(device, partial(read, adjacent=adjacent)) for adjacent in (False, True))
    return blocks * span * 4 / took / 1e9


def best(before: Row, now: Row) -> Row:
    """Each figure of two rows of one device where the device was the faster."""
    return {
        name: [pick(*pair) for pair in zip(before[name], now[name], strict=True)]
        if isinstance(now[name], list)
        else pick(before[name], now[name])
        for name, pick in BEST.items()
    }


@app.command
def measure(out: Path) -> None:
    """Add a row for each GPU of this machine to the JSON file `out`."""
    rows: dict[str, Row] = json.loads(out.read_text()) if out.exists() else {}
    for device in krn.devices():
        if isinstance(device.target, CPU):
            continue
        units = device.adapter.limits.compute_units or 1
        shared = [size for size in SIZES if size >= units * THREADS * RUN * 4]
        row = {
            "units": units,
            "launch": round(launched(device), 2),
            "queue": round(queued(device), 2),
            "chain": round(computed(device, 1, 1), 2),
            "issue": round(WARPS / computed(device, WARPS * units, RUN), 2),
            "work": round(worked(device), 4),
            "read": [round(waited(device, size), 1) for size in SIZES],
            "unit": [round(streamed(device, size, 1), 1) for size in SIZES[1:]],
            "device": [round(streamed(device, size, units), 1) for size in shared],
        }
        rows[device.target.arch] = best(rows.get(device.target.arch, row), row)
        log.info("%s %s", device.target.arch, rows[device.target.arch])
        out.write_text(json.dumps(rows, indent=1))


@app.command
def write(*paths: Path) -> None:
    """Write the shipped table from the rows of `paths`."""
    rows: dict[str, Row] = {}
    for path in paths:
        rows |= json.loads(path.read_text())
    lines = []
    for arch, row in sorted(rows.items()):
        lines += [
            f'    "{arch}": (',
            *(f"        {row[name]}," for name in ("units", "launch", "queue", "chain", "issue", "work")),
        ]
        lines += [f"        {tuple(row[name])}," for name in ("read", "unit", "device")] + ["    ),"]
    TABLE.write_text(HEADER + "\n".join(lines) + f"\n}}\nSIZES = {KIB}\n")


if __name__ == "__main__":
    app()
