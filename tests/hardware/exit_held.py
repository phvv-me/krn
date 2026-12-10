"""Whether the process exits quietly while a pinned launch of a kernel that can fail is still alive.

Such a launch keeps its quiet error buffers and gives them back to the stream's pool when it is collected. A kernel
that a module imported before krn still holds at exit, as pytest holds a failed test's traceback and its frames, is
freed when that module's globals go, after krn's own are gone: board 16's part 97g ended with three
`Exception ignored ... HeldFailures.__del__`. This launches a failing kernel on every device until its launch is
pinned, leaves the kernel among the globals of `logging`, which was imported first, and returns; the count of
`Exception ignored` in the process's output is the answer. A reference cycle in `__main__` does not show it: the
interpreter collects cycles before it clears any module. Run from a tree's root with `PYTHONPATH=src`."""

import logging

import numpy as np

import krn
from krn import T, Vector, items, kernel

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("exit-held")
CALLS = 64


@kernel
def halved_or_raised(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        if x[i] < 0.0:
            raise ValueError("negative input")
        out[i] = x[i] * 0.5


def main() -> None:
    for device in krn.devices():
        x = krn.tensor(np.ones(1, np.float32), device=device)
        out = krn.zeros(1, dtype=T.f32, device=device)
        for _ in range(CALLS):
            halved_or_raised(x, out)
        device.sync()
        log.info("%s: %d launches, out %s", device.target.arch, CALLS, float(out.numpy()[0]))
    vars(logging)["exit_held"] = halved_or_raised


if __name__ == "__main__":
    main()
