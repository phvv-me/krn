"""Read recent dispatches and stacks from a live Python worker.

The worker records its last four product decisions. The parent requests a
snapshot, then asks the worker's installed SIGUSR1 handler for a stack dump.
Interactive debugging uses `python -m pdb -p PID` on Python 3.14 or newer.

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
from krn import debug

log = logging.getLogger("attach")


def _check_history(found: debug.Snapshot) -> None:
    """Verify that the worker reported a bounded window of real schedules."""
    history = next(obj for obj in found.objects if obj.get("name") == "worker" and obj["type"] == "Recorder")
    events = history["events"]
    assert isinstance(events, list) and len(events) == 4
    for event in events:
        assert isinstance(event, dict) and event["operation"] == "matmul" and event["schedule_id"]
    log.info("most recent product: %s", events[-1])


async def serve() -> None:
    """Keep the worker alive with a bounded dispatch history."""
    device = krn.device()
    matrix = krn.tensor(np.eye(32, dtype=np.float32))
    history = debug.Recorder("worker", limit=4)
    debug.install()
    with history.trace("serve", where=krn.Watch(kind="selection")):
        for _ in range(6):
            result = matrix @ matrix
        np.testing.assert_array_equal(result.numpy(), np.eye(32))
        _check_history(debug.snapshot())
        sys.stdout.write("ready\n")
        sys.stdout.flush()
        while True:
            _ = matrix @ matrix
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
    assert found.pid == pid
    _check_history(found)
    main_stack = next(iter(found.threads.values()))
    log.info("%s %d threads; the main thread is at: %s", level, len(found.threads), main_stack[-1].strip())


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    env = os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)}
    command = [sys.executable, str(Path(__file__)), "--child"]
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        assert child.stdout is not None
        if child.stdout.readline().strip() != "ready":
            raise RuntimeError(f"worker exited before startup: {child.communicate()[1]}")
        try:
            attached(child.pid, level)
        except PermissionError as refusal:
            log.info(
                "%s OS refused the snapshot request: %s",
                level,
                refusal,
            )
        child.send_signal(signal.SIGUSR1)
        time.sleep(0.3)
    finally:
        child.kill()
        _, stderr = child.communicate()
    dump = stderr.splitlines()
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
