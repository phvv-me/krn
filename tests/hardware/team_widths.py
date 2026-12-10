"""What libgomp's team costs a CPU launch by its width, and two ways to keep narrow launches off a whole team.

A team of every core stopped libgomp from ending and restarting pool threads between launches of different widths
(`whole-team.diff`), and on a node of 72 cores it costs a launch of 4 chunks 20.3 us where a team of 4 cost 7.7
(`checks-1207-team-sizes-grace.toml`). This times an `items` loop of 4 to 128 chunks under a team of the launch's
chunks, fixed teams of 18, 36 and every core, a whole team whose members past the chunks return without touching the
claim counter (`Gated`), and a team as wide as the widest launch of the last `PATIENCE` (`Settled`); then the widest
and the narrowest launch in turn, and spells of `SPELL` narrow launches with one wide launch between them.

Run from a tree's root with `PYTHONPATH=src:.:tests/hardware`."""

import ctypes
import logging
import time
from collections.abc import Callable
from functools import partial

import numpy as np
from team_sizes import CHUNK, doubled, each, tasks

import krn
from krn import T
from krn._internals import jit
from krn.backends import _cpu
from krn.compiler.plan import CPU_WORKERS
from krn.runtime.fan_out import OPENMP, Teamed, fan_out

log = logging.getLogger("widths")
LADDER = (4, 8, 13, 16, 32, 128)
PATIENCE, SPELL, SPELLS = 256, 1000, 5
COUNTER = 128
GATED = f"""define void @krn.gated(ptr %claims) {{
entry:
  %chunks.at = getelementptr i8, ptr %claims, i64 16
  %chunks = load i64, ptr %chunks.at, align 8
  %member.at = getelementptr i8, ptr %claims, i64 24
  %member = load ptr, ptr %member.at, align 8
  %place = call i32 %member()
  %wide = zext i32 %place to i64
  %idle = icmp uge i64 %wide, %chunks
  br i1 %idle, label %done, label %join
join:
  %fn = load ptr, ptr %claims, align 8
  %frame.at = getelementptr i8, ptr %claims, i64 8
  %frame = load ptr, ptr %frame.at, align 8
  %next = getelementptr i8, ptr %claims, i64 {COUNTER}
  br label %claim
claim:
  %i = atomicrmw add ptr %next, i64 1 monotonic
  %more = icmp ult i64 %i, %chunks
  br i1 %more, label %run, label %done
run:
  call void %fn(ptr %frame, i64 %i)
  br label %claim
done:
  ret void
}}
"""
CLAIMS = ctypes.c_uint64 * (COUNTER // 8 + 1)


class Width(Teamed):
    """A team of `width` threads, or of the launch's chunks when `width` is 0."""

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        claims = (ctypes.c_uint64 * 4)(entry, frame, chunks, 0)
        self._parallel(self._team, ctypes.addressof(claims), self._width or min(chunks, CPU_WORKERS), 0)

    def __init__(self, parallel: Callable[[int, int, int, int], None], width: int) -> None:
        super().__init__(parallel)
        self._width = width


class Gated(Teamed):
    """A whole team whose members past the chunks return at once, the claim counter on a cache line of its own."""

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        claims = CLAIMS(entry, frame, chunks, self._member)
        self._parallel(self._team, ctypes.addressof(claims), CPU_WORKERS, 0)

    def __init__(self, parallel: Callable[[int, int, int, int], None]) -> None:
        super().__init__(parallel)
        layout = jit.host()
        text = f'target datalayout = "{layout.datalayout}"\ntarget triple = "{layout.triple}"\n{GATED}'
        self._engine = jit.compile(text, "krn.gated", 1, jit.OPTIMIZATION)
        self._team = self._engine.get_function_address("krn.gated")
        self._member = ctypes.cast(ctypes.CDLL(OPENMP).omp_get_thread_num, ctypes.c_void_p).value


class Settled(Teamed):
    """A team as wide as the widest launch of the last `PATIENCE`: it grows at once and narrows after that many."""

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        asked = min(chunks, CPU_WORKERS)
        if asked >= self._width:
            self._width, self._peak, self._narrow = asked, 0, 0
        else:
            self._peak, self._narrow = max(self._peak, asked), self._narrow + 1
            if self._narrow == PATIENCE:
                self._width, self._peak, self._narrow = self._peak, 0, 0
        claims = (ctypes.c_uint64 * 4)(entry, frame, chunks, 0)
        self._parallel(self._team, ctypes.addressof(claims), self._width, 0)

    def __init__(self, parallel: Callable[[int, int, int, int], None]) -> None:
        super().__init__(parallel)
        self._width = self._peak = self._narrow = 0


def spells(wide: Callable[[], None], narrow: Callable[[], None]) -> tuple[float, int]:
    """The microseconds a launch over `SPELLS` spells of `SPELL` narrow launches and one wide, and the threads born."""
    before = tasks()
    began = time.perf_counter()
    for _ in range(SPELLS):
        for _ in range(SPELL):
            narrow()
        wide()
    took = (time.perf_counter() - began) * 1e6 / (SPELLS * (SPELL + 1))
    return took, len(tasks() - before)


def measure(name: str, launches: dict[int, Callable[[], None]]) -> None:
    """Log the ladder, the widest and narrowest launch in turn, and the spells under the fan-out in place."""
    wide, narrow = launches[LADDER[-1]], launches[LADDER[0]]

    def pair() -> None:
        wide()
        narrow()

    for launch in launches.values():
        launch()
    log.info(
        "%s, us a launch by its chunks: %s", name, ", ".join(f"{n}: {each(run):.1f}" for n, run in launches.items())
    )
    before = tasks()
    log.info("%s: in turn %.1f us a pair, %d threads born", name, each(pair), len(tasks() - before))
    log.info("%s: spells %.1f us a launch, %d threads born", name, *spells(wide, narrow))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = next(each for each in krn.devices() if each.kind == "cpu")
    parallel = fan_out()._parallel
    ways = {
        "a team a launch's chunks": Width(parallel, 0),
        "a team of 18": Width(parallel, 18),
        "a team of 36": Width(parallel, 36),
        "a team of every core": Width(parallel, CPU_WORKERS),
        "gated": Gated(parallel),
        "settled": Settled(parallel),
    }
    log.info("%s, %d cores", device.target.arch, CPU_WORKERS)
    with device:
        held = {n: (krn.tensor(np.ones(n * CHUNK, np.float32)), krn.zeros(n * CHUNK, dtype=T.f32)) for n in LADDER}
        launches = {n: partial(doubled, x, out) for n, (x, out) in held.items()}
        for name, way in ways.items():
            _cpu.fan_out = lambda way=way: way
            measure(name, launches)


if __name__ == "__main__":
    main()
