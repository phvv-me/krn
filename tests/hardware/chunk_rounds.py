"""Time large `items` launches on the CPU under a count of chunks a worker is meant to take.

Equal cores take chunks in rounds, so `n` equal chunks on `w` workers last `ceil(n / w)` chunk-times where the work
is `n / w` of them. Logs, for an argmax over a dimension (an item walks `side` elements), a gather and a sum of two
vectors: the blocks, the chunks, the rounds, the waste that model predicts and the time of a call. The count is set
once, before any launch (`plan.CHUNKS_PER_WORKER`, which only a tree with `tests/hardware/fine-chunks.diff` has),
since a launch of tensors of the same layouts is not planned again: a first form of this probe changed it between
launches and timed one plan five times. Run from a tree's root with `PYTHONPATH=tests/bench/harness/src:src:.`;
argv: the side of the argmax's cube, the items of the other two, the calls a batch and the chunks a worker."""

import logging
import sys
from collections.abc import Callable

import numpy as np
from run_rounding import Counted, Planned, added, gathered, timed

import krn
from krn import T
from krn.backends import _cpu
from krn.compiler import plan as planning
from tests.bench.L1_reduction._krn import argument

log = logging.getLogger("chunk_rounds")


def measured(name: str, call: Callable[[], None], counted: Counted, planned: Planned, calls: int) -> None:
    """Log one kernel's run, blocks, chunks, rounds, predicted waste and time."""
    call()
    took, chunks, workers = timed(call, calls), counted.chunks, _cpu.CPU_WORKERS
    rounds = -(-chunks // workers)
    log.info(
        "%s, %d chunks a worker: run %d, %d blocks, %d chunks, %d rounds, %.0f%% waste predicted, %.1f us a call",
        name,
        planning.CHUNKS_PER_WORKER,
        planned.items,
        planned.blocks,
        chunks,
        rounds,
        100 * (rounds * workers / chunks - 1),
        took,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    side, count, calls, per_worker = (int(value) for value in sys.argv[1:5])
    counted, planned = Counted(), Planned()
    _cpu.fan_out, _cpu.plan = (lambda: counted), planned
    planning.CHUNKS_PER_WORKER = _cpu.CHUNKS_PER_WORKER = per_worker
    device = next(each for each in krn.devices() if each.kind == "cpu")
    rng = np.random.default_rng(0)
    cube = rng.standard_normal((side, side, side), np.float32)
    table, places = rng.standard_normal(count, np.float32), rng.integers(0, count, count)
    with device:
        x, best = krn.tensor(cube), krn.empty((side, side), dtype=T.i64)
        measured(f"argmax at {side} cubed", lambda: argument(x, best, 1.0), counted, planned, calls)
        values, at, out = krn.tensor(table), krn.tensor(places), krn.empty(count, dtype=T.f32)
        measured(f"gather of {count} items", lambda: gathered(values, at, out), counted, planned, calls)
        measured(f"sum of two vectors of {count}", lambda: added(values, values, out), counted, planned, calls)


if __name__ == "__main__":
    main()
