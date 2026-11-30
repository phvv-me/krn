"""The schedules of a tiled product on the first GPU, measured: for each stored type, shape, tile, K step, stage count
and thread count, the steady time a call, whether the result is right, and the route the compiler took. One JSON
line a point, written as it is measured, so a stopped run keeps what it has.

python sweep.py <out.jsonl> [--quick] [--shapes MxKxN,...] [--tiles RxC,...] [--steps 16,32] [--stages 1,2]
                [--threads 128,256] [type ...]
"""

import json
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from itertools import product

import numpy as np

import krn
from krn import Tiles, block, kernel, pipelined, zeros
from krn import types as T
from krn.errors import CaptureError

logger = logging.getLogger(__name__)
TYPES = ("f16", "bf16", "f32", "f8e4m3fn", "f4e2m1")
SHAPES = ((1024, 1024, 1024), (4096, 4096, 4096), (512, 4096, 4096))
TILES = ((64, 64), (128, 64), (64, 128), (128, 128), (256, 128))
STEPS = (16, 32)
STAGES = (1, 2, 3, 4)
THREADS = (128, 256, 512)
SLOW = 2**33  # multiply-adds past which a float32 product, which no matrix unit takes on a card, is left out
# (an Apple GPU's matrix unit takes float32, so no product is left out there)


@kernel
def multiply(a, b, c, rows_of: int, cols_of: int, step: int, stages: int) -> None:
    rows, cols = block.tile(rows_of, cols_of)
    acc = zeros(T.f32, rows_of, cols_of)
    for ks in pipelined(a.shape[1], step, stages=stages):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


def steady(call: Callable[[], None], sync: Callable[[], None], budget: float = 1.0) -> float:
    """The best mean of 5 batches of `call`, in microseconds, a batch sized to last a tenth of `budget` seconds."""
    for _ in range(2):
        call()
    sync()
    start = time.perf_counter()
    call()
    sync()
    calls = max(2, min(200, int(budget / 10 / max(time.perf_counter() - start, 1e-6))))
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(calls):
            call()
        sync()
        best = min(best, (time.perf_counter() - start) / calls)
    return best * 1e6


def chosen(decisions) -> dict[str, str]:
    """What the matrix pass decided, read from an explanation: the route, the stages and the type of the dot."""
    found = {}
    for stage, what, why in decisions:
        if stage != "il matrix":
            continue
        if what.startswith("accumulator"):
            found["route"] = "unit" if "matrix unit" in why else "registers"
        if what == "stages of the k loop":
            found["ring"] = (
                "converted"
                if "converts" in why
                else "direct"
                if "asynchronous" in why
                else "registers"
                if "plain loads" in why
                else "none"
            )
        if what.startswith("type of the dot"):
            found["through"] = why.split(" is a value of ")[1].split(",")[0]
    return found


def point(device, a, b, c, want: np.ndarray, schedule: tuple[int, int, int, int], threads: int) -> dict:
    """One schedule measured: its time, error and decisions, or why the compiler refuses it."""
    launch = replace(Tiles(c.shape, schedule[:2]).blocks, threads=threads)
    call = partial(multiply[device], a, b, c, *schedule, launch=launch)
    try:
        call()
    except CaptureError as refusal:
        return {"refused": f"{type(refusal).__name__}: {' '.join(str(refusal).split())[:200]}"}
    error = float(np.abs(c.numpy() - want).max()) / (float(np.abs(want).max()) or 1.0)
    decisions = multiply[device].explain(a, b, c, *schedule, launch=launch).decisions
    return {"error": error, "us": steady(call, device.sync), **chosen(decisions)}


def option(name: str, default: tuple, parse: Callable[[str], object] = int) -> tuple:
    """The comma separated values of `--name` on the command line, each read by `parse`, or `default`."""
    if name not in sys.argv:
        return default
    return tuple(parse(each) for each in sys.argv[sys.argv.index(name) + 1].split(","))


def sweep(path: str, names: tuple[str, ...], quick: bool) -> None:
    device = next(d for d in krn.devices() if d.kind == "gpu")
    rng = np.random.default_rng(0)
    tiles = option("--tiles", TILES[::3] if quick else TILES, lambda each: tuple(map(int, each.split("x"))))
    shapes = option("--shapes", SHAPES[:1] if quick else SHAPES, lambda each: tuple(map(int, each.split("x"))))
    grid = list(
        product(
            tiles,
            option("--steps", STEPS[1:] if quick else STEPS),
            option("--stages", STAGES[:2] if quick else STAGES),
            option("--threads", THREADS[:1] if quick else THREADS),
        )
    )
    with open(path, "a") as out:
        for name, (m, k, n) in product(names, shapes):
            if name == "f32" and m * k * n > SLOW and device.target.vendor != "apple":
                continue
            a, b = (
                krn.tensor(rng.uniform(-1, 1, shape).astype(np.float32), dtype=getattr(T, name), device=device)
                for shape in ((m, k), (k, n))
            )
            want = a.numpy().astype(np.float64) @ b.numpy().astype(np.float64)
            c = krn.zeros((m, n), dtype=T.f32, device=device)
            for (tile_m, tile_n), step, stages, threads in grid:
                where = dict(arch=device.target.arch, stored=name, m=m, k=k, n=n, threads=threads)
                schedule = dict(tile_m=tile_m, tile_n=tile_n, step=step, stages=stages)
                measured = point(device, a, b, c, want, (tile_m, tile_n, step, stages), threads)
                out.write(json.dumps(where | schedule | measured) + "\n")
                out.flush()
            logger.info(f"{name} {m}x{k}x{n} done")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asked = tuple(name for name in sys.argv[2:] if name in TYPES)
    sweep(sys.argv[1], asked or TYPES, "--quick" in sys.argv)
