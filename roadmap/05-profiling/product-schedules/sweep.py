"""The schedules of a tiled product on the first GPU, measured: for each stored type, written form, shape, tile, K
step, stage count and thread count, the steady time a call, whether the result is right, and the route the compiler
took. One JSON line a point, written as it is measured, so a stopped run keeps what it has.

The written form is `native`, the product as written in its stored type (the compiler takes the instruction that
multiplies the type as stored where the target has one), or `half`, the same product with both operands converted to
float16 where they are loaded, which is the matrix unit's float16 instruction on every card.

python sweep.py <out.jsonl> [--quick] [--narrow] [--shapes MxKxN,...] [--tiles RxC,...] [--steps 16,32]
                [--stages 1,2] [--threads 128,256] [type ...]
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
NARROW_TYPES = ("f8e4m3fn", "f8e5m2", "f6e3m2", "f6e2m3", "f4e2m1")
SHAPES = ((1024, 1024, 1024), (4096, 4096, 4096), (512, 4096, 4096))
TILES = ((64, 64), (128, 64), (64, 128), (128, 128), (256, 128))
STEPS = (16, 32)
STAGES = (1, 2, 3, 4)
THREADS = (128, 256, 512)
NARROW_STEPS = (32, 64)
NARROW_STAGES = (1, 2, 3)
NARROW_THREADS = (128, 256)
SLOW = 2**33  # multiply-adds past which a float32 product, which no matrix unit takes on a card, is left out
# (an Apple GPU's matrix unit takes float32, so no product is left out there)


@kernel
def multiply(a, b, c, rows_of: int, cols_of: int, step: int, stages: int) -> None:
    rows, cols = block.tile(rows_of, cols_of)
    acc = zeros(T.f32, rows_of, cols_of)
    for ks in pipelined(a.shape[1], step, stages=stages):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


@kernel
def multiply_half(a, b, c, rows_of: int, cols_of: int, step: int, stages: int) -> None:
    rows, cols = block.tile(rows_of, cols_of)
    acc = zeros(T.f32, rows_of, cols_of)
    for ks in pipelined(a.shape[1], step, stages=stages):
        acc += a[rows, ks].to(T.f16) @ b[ks, cols].to(T.f16)
    c[rows, cols] = acc


KERNELS = {"native": multiply, "half": multiply_half}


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
    """What the matrix pass decided, read from an explanation: the route, the stages, the type and the instruction."""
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
        if what.startswith("instruction of the dot"):
            found["instruction"] = why.split(": the unit")[0]
    return found


def point(device, kernel_of, a, b, c, want: np.ndarray, schedule: tuple[int, int, int, int], threads: int) -> dict:
    """One schedule measured: its time, error and decisions, or why the compiler refuses it."""
    launch = replace(Tiles(c.shape, schedule[:2]).blocks, threads=threads)
    call = partial(kernel_of[device], a, b, c, *schedule, launch=launch)
    try:
        call()
    except CaptureError as refusal:
        return {"refused": f"{type(refusal).__name__}: {' '.join(str(refusal).split())[:200]}"}
    error = float(np.abs(c.numpy() - want).max()) / (float(np.abs(want).max()) or 1.0)
    decisions = kernel_of[device].explain(a, b, c, *schedule, launch=launch).decisions
    return {"error": error, "us": steady(call, device.sync), **chosen(decisions)}


def option(name: str, default: tuple, parse: Callable[[str], object] = int) -> tuple:
    """The comma separated values of `--name` on the command line, each read by `parse`, or `default`."""
    if name not in sys.argv:
        return default
    return tuple(parse(each) for each in sys.argv[sys.argv.index(name) + 1].split(","))


def sweep(path: str, names: tuple[str, ...], quick: bool, narrow: bool) -> None:
    device = next(d for d in krn.devices() if d.kind == "gpu")
    rng = np.random.default_rng(0)
    steps, stages, threads_of = (NARROW_STEPS, NARROW_STAGES, NARROW_THREADS) if narrow else (STEPS, STAGES, THREADS)
    tiles = option("--tiles", TILES[::3] if quick else TILES, lambda each: tuple(map(int, each.split("x"))))
    shapes = option(
        "--shapes",
        SHAPES[:1] if quick else SHAPES[:2] if narrow else SHAPES,
        lambda each: tuple(map(int, each.split("x"))),
    )
    grid = list(
        product(
            tiles,
            option("--steps", steps[1:] if quick else steps),
            option("--stages", stages[:2] if quick else stages),
            option("--threads", threads_of[:1] if quick else threads_of),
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
            for route in KERNELS if narrow and name not in ("f16", "bf16", "f32") else ("native",):
                for (tile_m, tile_n), step, count, threads in grid:
                    where = dict(arch=device.target.arch, stored=name, written=route, m=m, k=k, n=n, threads=threads)
                    schedule = dict(tile_m=tile_m, tile_n=tile_n, step=step, stages=count)
                    measured = point(device, KERNELS[route], a, b, c, want, (tile_m, tile_n, step, count), threads)
                    out.write(json.dumps(where | schedule | measured) + "\n")
                    out.flush()
            logger.info(f"{name} {m}x{k}x{n} done")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asked = tuple(name for name in sys.argv[2:] if name in {*TYPES, *NARROW_TYPES})
    narrow = "--narrow" in sys.argv
    sweep(sys.argv[1], asked or (NARROW_TYPES if narrow else TYPES), "--quick" in sys.argv, narrow)
