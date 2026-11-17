"""Attach to a process that is already running, ask it what it is doing, and dump its stacks when it is stuck

Python 3.14 can attach to a live interpreter without a debugger: `python -m pdb -p PID` for a person, `sys.remote_exec`
for a program. `debug.attach(pid)` injects a script that calls `debug.snapshot()` in the target and returns a typed
`Snapshot`: the interpreter and build kind, the `KRN_*` variables, what every watched object reports (a device stream:
its queue length, whether a worker drains it, the next task, any sticky error) and the stack of every thread. The OS
must let you trace the process, the interpreter versions and build kind must match, and the target must reach a safe
point; a process stuck in a driver call raises `TimeoutError`, and `debug.install()` there arms `kill -USR1 PID` to dump
all stacks. On macOS the attach needs root or the `com.apple.system-task-ports` entitlement, and without it `attach`
raises `PermissionError: Cannot get task port`. This file catches that refusal and prints it, then shows what needs no
task port: the stack dump of the child on SIGUSR1, and the snapshot of this process. The child launches on the device
forever, the way an engine would.

Milestone: 5
Topics: attach, snapshot, stuck processes, remote debugging
Needs: 800_launch_overlap_device_and_python_work
"""

import asyncio
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import krn
from krn import Items, T, Vector, debug, grid, kernel

log = logging.getLogger("attach")


@kernel
def saxpy(a: T.f32, x: Vector[T.f32], y: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = a * x[i] + y[i]


async def serve() -> None:
    """The child: launch work on the default stream forever, the way an engine would."""
    device = krn.device()
    x, y = (
        krn.tensor(np.ones(1 << 16, np.float32), device=device),
        krn.tensor(np.zeros(1 << 16, np.float32), device=device),
    )
    debug.install()
    saxpy(T.f32(0.5), x, y, launch=Items(1 << 16))
    await device.record()
    sys.stdout.write("ready\n")
    sys.stdout.flush()
    while True:
        saxpy(T.f32(0.5), x, y, launch=Items(1 << 16))
        await device.record()
        await asyncio.sleep(0.02)


def attached(pid: int, level: str) -> None:
    """Attach to the child and log what it reports: its interpreter, its watched objects and its main thread."""
    started = time.perf_counter()
    found = debug.attach(pid, timeout=30)
    log.info("%s attached to pid %d in %.0f ms", level, found.pid, 1e3 * (time.perf_counter() - started))
    log.info(
        "%s python %s, free-threaded %s, argv %s",
        level,
        found.python,
        found.free_threaded,
        [Path(a).name for a in found.argv],
    )
    for obj in found.objects:
        log.info("%s watched: %s", level, obj)
    main_stack = next(iter(found.threads.values()))
    log.info("%s %d threads; the main thread is at: %s", level, len(found.threads), main_stack[-1].strip())


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    env = os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)}
    command = [sys.executable, str(Path(__file__)), "--child"]
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "ready"
        try:
            attached(child.pid, level)
        except PermissionError as refusal:
            log.info(
                "%s attach refused by the OS, which needs root or the task-port entitlement on macOS: %s",
                level,
                refusal,
            )
        child.send_signal(signal.SIGUSR1)  # faulthandler writes every stack to stderr, without the interpreter
        time.sleep(0.3)
    finally:
        child.kill()
        _, stderr = child.communicate()
    dump = stderr.splitlines()
    # faulthandler writes "Current thread" for the thread the signal interrupted, and "Thread" for the others, so the
    # first header is the one that exists in every dump, whichever thread the signal reached
    current = next(index for index, line in enumerate(dump) if line.startswith(("Current thread", "Thread ")))
    log.info(
        "%s after SIGUSR1 the child's stderr has %d lines; its first thread is at: %s",
        level,
        len(dump),
        dump[current + 1].strip(),
    )
    here = debug.snapshot()
    log.info(
        "%s this process: python %s, %d threads, %d watched objects",
        level,
        here.python,
        len(here.threads),
        len(here.objects),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if "--child" in sys.argv:
        asyncio.run(serve())
    else:
        main()
