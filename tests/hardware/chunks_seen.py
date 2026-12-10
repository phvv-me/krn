"""Log the chunks the CPU fan-out is asked for by the mean reduction and layer norm cells, with Linux's `least` of 4."""

import logging

import numpy as np

import krn
from krn import T, math
from krn.backends import _cpu
from krn.runtime.fan_out import FanOut, fan_out
from tests.bench.L1_reduction._krn import argument, reduced

log = logging.getLogger("chunks")
REAL = fan_out()


class Seen(FanOut):
    """The host's fan-out with Linux's `least`, logging the chunks of each launch it runs."""

    least = 4

    def __call__(self, entry: int, frame: int, chunks: int) -> None:
        log.info("  a fan-out of %d chunks", chunks)
        REAL(entry, frame, chunks)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seen = Seen()
    _cpu.fan_out = lambda: seen
    device = next(each for each in krn.devices() if each.kind == "cpu")
    with device:
        for side in (1, 10, 100):
            x = krn.tensor(np.ones((side, side, side), np.float32))
            y = krn.empty((side, side), dtype=T.f32)
            out = krn.empty((side, side), dtype=T.i64)
            log.info("mean at %d cubed", side)
            reduced(x, y, op=math.mean)
            log.info("argmax at %d cubed", side)
            argument(x, out, 1.0)


if __name__ == "__main__":
    main()
