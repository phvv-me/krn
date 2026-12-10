"""Times an elementwise function on the CPU device under a forced number of chunks, to read what a chunk costs.

For each count of values and each function of `krn.math`, the launch of `each` is cut into 1, 2, 4, 8, 16, 32 and 64
chunks (as many as its blocks allow) and timed warm: the least of five batches. The line of one chunk is the work on
one core; the others add the fan-out's cost for that many chunks and divide the work. Each line also has the weight
the backend gives an item, the chunks it would have chosen and the launches that ran forced. A launch is staged once
and kept by the library, so replacing the rule that stages it (`_cpu._step`) forced nothing (PBS 4432898,
2026-12-08): the chunks are forced where a staged launch runs, in the words of its frame. Run from a tree's root with
`PYTHONPATH=src:.`; argv: the calls a batch, the counts joined by commas, then the function names."""

import logging
import sys
import time
from collections.abc import Callable
from functools import partial

import numpy as np

import krn
from krn import T, math
from krn.backends import _cpu
from krn.lib.maps import each
from krn.runtime.api import Stream

logging.basicConfig(level=logging.INFO, format="%(message)s")
EXECUTE = _cpu.Called._execute
CHUNKS = (1, 2, 4, 8, 16, 32, 64)


class Forced:
    """A staged CPU launch run in a forced number of chunks, keeping what its own rule chose."""

    def __call__(self, called: _cpu.Called, stream: Stream, packed: bytes) -> None:
        x, y, z, _ = called.geometry
        blocks = x * y * z
        self.chosen, self.weight, self.blocks = -(-blocks // called.step), called.program.weight, blocks
        step = -(-blocks // self.chunks) if self.chunks else called.step
        words = list(called.program.words.unpack(packed))
        words[-2] = step
        vars(called)["chunks"] = -(-blocks // step)
        self.ran += bool(self.chunks)
        EXECUTE(called, stream, called.program.words.pack(*words))

    def __init__(self) -> None:
        self.chunks = self.chosen = self.weight = self.blocks = self.ran = 0


def timed(calls: int, device: krn.Device, launch: Callable[[], None]) -> float:
    """The least seconds a call of `launch` took over five batches of `calls`."""
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(calls):
            launch()
        device.sync()
        best = min(best, (time.perf_counter() - start) / calls)
    return best


def main() -> None:
    calls, counts, names = int(sys.argv[1]), [int(count) for count in sys.argv[2].split(",")], sys.argv[3:]
    forced = Forced()
    _cpu.Called._execute = lambda called, stream, packed: forced(called, stream, packed)
    device = next(device for device in krn.devices() if device.kind == "cpu")
    with device, krn.configure(**{"cache.disk": False}):
        for count in counts:
            x = krn.tensor(np.random.default_rng(0).uniform(0.1, 20, count).astype(np.float32), dtype=T.f32)
            out = krn.empty(x.shape, dtype=T.f32)
            for name in names:
                launch = partial(each, x, out, fn=getattr(math, name), acc=T.f32)
                forced.chunks = forced.ran = 0
                launch()
                device.sync()
                chosen, times = forced.chosen, []
                for chunks in (n for n in CHUNKS if n <= forced.blocks):
                    forced.chunks = chunks
                    times.append(f"{chunks}: {timed(calls, device, launch) * 1e6:.1f}")
                logging.info(
                    "%s %d: weight %d, %d blocks, rule %d chunks, %d forced; us by chunks %s",
                    name,
                    count,
                    forced.weight,
                    forced.blocks,
                    chosen,
                    forced.ran,
                    ", ".join(times),
                )


main()
