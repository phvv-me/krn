"""Measured device tags (roadmap #hw-probe-tags), each set beside the driver's and krn's facts' answers.

Each feature of each device krn lists is measured on the device by a krn kernel (kernels.py) and set beside
what the driver reports (`Adapter.limits`) and what krn's facts state (`Target`, the peak tables), so the hand-written
facts are checked, a device that refuses a probe says why, and the table can serve as a device's first analysis on
krn.dev. Times are the host's wall over synchronized batches, the median of five. A capacity keeps the refusal that
bounded it, which tells a limit krn's facts impose from one the device does.

argv: the JSON file to write, then any tag name prefixes to measure only those. Run from a tree's root with
`PYTHONPATH=src:.`.
"""

import json
import logging
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from kernels import adds, chase, copy, fma_chains, lanes, stage, touch

import krn
from krn import Blocks, lib
from krn import types as T
from krn.errors import BackendUnavailable, CaptureError, HardwareError, KernelError, KernelErrorGroup

log = logging.getLogger("device_tags")
THREADS = 256
BATCHES = 5
REFUSALS = (BackendUnavailable, CaptureError, HardwareError, KernelError, KernelErrorGroup)
LINE = 16  # int32 slots from one visited slot to the next in the latency chase: 64 bytes, at most a line everywhere
type Probe = Callable[[krn.Device], tuple[float, str]]
type Answer = Callable[[krn.Device], float | None]
type Cell = str | float | None


def _unknown(_device: krn.Device) -> float | None:
    return None


@dataclass(frozen=True, kw_only=True)
class Tag:
    """A feature measured on a device, with the driver's and the facts' answers where they give one.

    measure: returns the value and a note, for a capacity the refusal that bounded it and for a product the body and
        the side; raises one of REFUSALS where the device refuses the probe.
    """

    name: str
    unit: str
    method: str
    measure: Probe
    driver: Answer = _unknown
    facts: Answer = _unknown

    def read(self, device: krn.Device) -> dict[str, Cell]:
        found: dict[str, Cell] = {"tag": self.name, "unit": self.unit, "method": self.method}
        found |= {"driver": self.driver(device), "facts": self.facts(device)}
        try:
            value, bound = self.measure(device)
        except REFUSALS as error:
            return found | {"measured": None, "bound": "", "refusal": refusal(error)}
        return found | {"measured": value, "bound": bound, "refusal": ""}


def refusal(error: Exception) -> str:
    """Return the refusal's message without the source position before it, which names local paths."""
    text = str(error)
    return (text.partition("error: ")[2] or text)[:300]


def seconds(call: Callable[[], krn.Tensor | None], device: krn.Device, calls: int) -> float:
    """Return the median wall time of one call, over BATCHES synchronized batches of `calls`."""
    call()
    device.sync()
    times = []
    for _ in range(BATCHES):
        start = time.perf_counter()
        for _ in range(calls):
            call()
        device.sync()
        times.append((time.perf_counter() - start) / calls)
    return statistics.median(times)


def _bisected(attempt: Callable[[int], None], bounds: tuple[int, int, int, int], why: str) -> tuple[float, str]:
    """Return the largest size that runs between two bounds, scaled, and the refusal above it.

    bounds: a size `attempt` ran, one it refused, the step the search stops at and the scale of a size.
    """
    runs, refused, step, scale = bounds
    while refused - runs > step:
        middle = (runs + refused) // 2 // step * step
        try:
            attempt(middle)
        except REFUSALS as error:
            refused, why = middle, refusal(error)
        else:
            runs = middle
    return float(scale * runs), why


def doubled(attempt: Callable[[int], None], first: int, last: int, scale: int = 1) -> tuple[float, str]:
    """Return the largest size `attempt` runs, doubling from `first` to `last`, and what stopped it.

    After the first refusal the gap is halved down to `first`, since a limit is seldom a power of two: doubling read
    the GH200's 227 KiB of shared memory a block as 128 (December 7).
    attempt: runs one size and synchronizes, raising one of REFUSALS where krn's compiler or the device refuses it.
    """
    largest, size = 0, first
    while size <= last:
        try:
            attempt(size)
        except REFUSALS as error:
            if not largest:
                raise
            return _bisected(attempt, (largest, size, first, scale), refusal(error))
        largest, size = size, 2 * size
    return float(scale * largest), f"none up to {scale * last}"


def launch_floor(device: krn.Device) -> tuple[float, str]:
    out = krn.empty(1, dtype=T.f32, device=device)

    def call() -> None:
        touch(out, launch=Blocks(1, threads=1))
        device.sync()

    return seconds(call, device, 200) * 1e6, ""


def launch_queued(device: krn.Device) -> tuple[float, str]:
    out = krn.empty(1, dtype=T.f32, device=device)
    return seconds(lambda: touch(out, launch=Blocks(1, threads=1)), device, 2000) * 1e6, ""


def copy_bandwidth(device: krn.Device) -> tuple[float, str]:
    n = 2**26
    x = krn.tensor(np.ones(n, np.float32), device=device)
    out = krn.empty(n, dtype=T.f32, device=device)
    launch = Blocks(n // THREADS, threads=THREADS)
    return 8 * n / seconds(lambda: copy(x, out, launch=launch), device, 20) / 1e9, ""


def upload_bandwidth(device: krn.Device) -> tuple[float, str]:
    host = np.ones(2**26, np.float32)
    return host.nbytes / seconds(lambda: krn.tensor(host, device=device), device, 5) / 1e9, ""


def warp_lanes(device: krn.Device) -> tuple[float, str]:
    out = krn.empty(THREADS, dtype=T.u64, device=device)
    lanes(out, launch=Blocks(1, threads=THREADS))
    masks = out.numpy()[: THREADS // device.target.warp_size]
    return float(max(bin(int(m)).count("1") for m in masks)), ""


def shared_bytes(device: krn.Device) -> tuple[float, str]:
    x = krn.tensor(np.arange(THREADS, dtype=np.float32), device=device)
    out = krn.empty(THREADS, dtype=T.f32, device=device)

    def attempt(words: int) -> None:
        stage(x, out, words, launch=Blocks(1, threads=THREADS))
        device.sync()

    return doubled(attempt, THREADS, 2**18, scale=4)


def block_threads(device: krn.Device) -> tuple[float, str]:
    out = krn.empty(1, dtype=T.f32, device=device)

    def attempt(threads: int) -> None:
        touch(out, launch=Blocks(1, threads=threads))
        device.sync()

    return doubled(attempt, device.target.warp_size, 2**14)


def fma_rate(dtype: str) -> Probe:
    """Return the probe of the FMA rate in `dtype`, sixteen chains a thread over 2**20 threads."""

    def measure(device: krn.Device) -> tuple[float, str]:
        n, rounds = 2**20, 1024
        x = krn.full(n, 0.5, dtype=getattr(T, dtype), device=device)
        out = krn.empty(n, dtype=getattr(T, dtype), device=device)
        launch = Blocks(n // THREADS, threads=THREADS)
        return 2 * 16 * rounds * n / seconds(lambda: fma_chains(x, out, rounds, launch=launch), device, 3) / 1e9, ""

    return measure


def product_rate(dtype: str) -> Probe:
    """Return the probe of the rate krn's general product `lib.matmul` reaches on squares in `dtype`.

    The side doubles from 256 until a call lasts 50 ms or the side reaches 8,192, so a slow body stops early, and the
    note names the body the dispatcher took.
    """

    def measure(device: krn.Device) -> tuple[float, str]:
        side, took = 128, 0.0
        while took < 0.05 and side < 8192:
            side *= 2
            square = krn.full((side, side), 0.5, dtype=getattr(T, dtype), device=device)
            out = krn.empty((side, side), dtype=getattr(T, dtype), device=device)
            took = seconds(lambda square=square, out=out: lib.matmul(square, square, out=out), device, 1)
        with device:
            body = lib.explain_matmul(square, square, out=out).algorithm
        return 2 * side**3 / took / 1e9, f"{body} at {side} a side"

    return measure


def load_latency(kib: int) -> Probe:
    """Return the probe of one dependent load's latency over a working set of `kib` KiB.

    The ladder of working sets steps up where a cache ends. The long chase goes twice round the whole cycle, at least
    2**18 steps, and the time of a quarter of it is taken off, which leaves out the launch and the synchronize. A chase
    of 2**18 steps alone touched 16 MiB of lines at every larger set, which Grace's 114 MB L3 held, and a step of 128
    bytes left half of each set out of Grace's 64-byte lines (December 7). The note says whether one lap came back to
    the first slot, which shows every load ran.
    """

    def measure(device: krn.Device) -> tuple[float, str]:
        slots = kib * 1024 // (4 * LINE)
        visit = np.random.default_rng(5).permutation(slots).astype(np.int32) * LINE
        order = np.zeros(slots * LINE, np.int32)
        order[visit] = np.roll(visit, -1)
        held, out = krn.tensor(order, device=device), krn.empty(1, dtype=T.i32, device=device)
        steps = max(2**18, 2 * slots)
        short, long = (
            seconds(lambda s=count: chase(held, out, s, launch=Blocks(1, threads=1)), device, 3)
            for count in (steps // 4, steps)
        )
        chase(held, out, slots, launch=Blocks(1, threads=1))
        closed = "one lap closes the cycle" if out.numpy()[0] == 0 else f"one lap ended at {out.numpy()[0]}, not 0"
        return (long - short) / (steps - steps // 4) * 1e9, closed

    return measure


def atomic_rate(dtype: str, *, spread: bool) -> Probe:
    """Return the probe of atomic adds in `dtype` from 2**20 threads, spread or to one address."""

    def measure(device: krn.Device) -> tuple[float, str]:
        n, rounds = 2**20, 16
        bins = krn.zeros(n if spread else 1, dtype=getattr(T, dtype), device=device)
        launch = Blocks(n // THREADS, threads=THREADS)
        return n * rounds / seconds(lambda: adds(bins, rounds, launch=launch), device, 3) / 1e9, ""

    return measure


TAGS: tuple[Tag, ...] = (
    Tag(
        name="launch_and_sync",
        unit="us",
        method="one kernel writing one element, launched and synchronized one call at a time",
        measure=launch_floor,
    ),
    Tag(
        name="launch_queued",
        unit="us",
        method="the same kernel launched 2,000 times back to back, then one synchronize",
        measure=launch_queued,
    ),
    Tag(
        name="copy_bandwidth",
        unit="GB/s",
        method="a float32 copy of 256 MiB, one thread an element, bytes read plus written over the time",
        measure=copy_bandwidth,
        facts=lambda device: device.adapter.peak.memory_bandwidth_gbs,
    ),
    Tag(
        name="upload_bandwidth",
        unit="GB/s",
        method="a 256 MiB float32 NumPy array made a device tensor, bytes over the time",
        measure=upload_bandwidth,
    ),
    Tag(
        name="warp_lanes",
        unit="lanes",
        method="the lanes of a full warp that answer a ballot of True",
        measure=warp_lanes,
        driver=lambda device: device.adapter.limits.subgroup_size,
        facts=lambda device: device.target.warp_size,
    ),
    Tag(
        name="shared_bytes_per_block",
        unit="bytes",
        method="the largest shared float32 array a block of 256 threads compiles and runs, bisected to 1 KiB",
        measure=shared_bytes,
        driver=lambda device: device.adapter.limits.shared_memory_per_block,
        facts=lambda device: device.target.shared_bytes,
    ),
    Tag(
        name="threads_per_block",
        unit="threads",
        method="the largest block that launches a kernel writing one element, bisected to one warp",
        measure=block_threads,
        driver=lambda device: device.adapter.limits.max_threads_per_block,
    ),
    *(
        Tag(
            name=f"fma_rate_{dtype}",
            unit="GFLOP/s",
            method=f"sixteen independent {dtype} chains of 1,024 rounds a thread of krn's math.fma, 2 FLOP an FMA",
            measure=fma_rate(dtype),
            facts=lambda device, dtype=dtype: device.adapter.peak.flops.get(dtype) if dtype in {"f64", "f32"} else None,
        )
        for dtype in ("f64", "f32", "f16", "bf16")
    ),
    *(
        Tag(
            name=f"product_rate_{dtype}",
            unit="GFLOP/s",
            method=f"lib.matmul of two {dtype} squares into {dtype}, 2 n**3 FLOP, at the side named beside the body",
            measure=product_rate(dtype),
            facts=lambda device, dtype=dtype: device.adapter.peak.flops.get(dtype),
        )
        for dtype in ("f32", "f16", "bf16")
    ),
    *(
        Tag(
            name=f"load_latency_{kib}k",
            unit="ns",
            method=f"one thread loading each slot's successor in a random cycle over {kib} KiB, 64 bytes a step",
            measure=load_latency(kib),
        )
        for kib in (4**k * 8 for k in range(9))
    ),
    *(
        Tag(
            name=f"atomic_add_{dtype}_{'spread' if spread else 'one_address'}",
            unit="Gadd/s",
            method=f"2**20 threads adding 1 sixteen times with atomic.add, {'spread' if spread else 'to one address'}",
            measure=atomic_rate(dtype, spread=spread),
        )
        for dtype in ("u32", "f32")
        for spread in (False, True)
    ),
)


def main(path: str, prefixes: Sequence[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    chosen = [tag for tag in TAGS if tag.name.startswith(tuple(prefixes) or ("",))]
    table = {}
    for device in krn.devices():
        readings = [tag.read(device) for tag in chosen]
        table[f"{device.adapter.name} ({device.kind})"] = readings
        log.info("%s, %s", device.adapter.name, device.kind)
        for r in readings:
            shown = f"{r['measured']:.4g}" if r["measured"] is not None else f"refused: {str(r['refusal'])[:90]}"
            log.info("  %-24s %-14s driver %s, facts %s  (%s)", r["tag"], shown, r["driver"], r["facts"], r["unit"])
    with open(path, "w") as file:
        json.dump(table, file, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
