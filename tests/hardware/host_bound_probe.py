"""What bounds a job's host memory on this node, and whether `RLIMIT_DATA` turns an array past it into MemoryError.

Linux grants an array of any size and kills the process once its pages pass the job's limit, which ended a whole
kbench session on Grace (board 16's part 97n). This logs the memory mainboard names for the job, the cgroup's limit
and use, the process's limits and the node's memory; then bounds the process's private memory at the bytes of argv[1]
(the job's own when 0), asks NumPy for argv[2] bytes and touches them, and last runs one krn kernel on every device
under the bound. A MemoryError is the answer wanted; a kill is the bug. Run from a tree's root with `PYTHONPATH=src`."""

import logging
import os
import resource
import sys
from pathlib import Path

import numpy as np

import krn
from krn import T, items, kernel

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("host-bound")


@kernel
def double(x, out):
    for i in items(out):
        out[i] = x[i] * T.f32(2)


def cgroup_files() -> list[Path]:
    """The memory files of this process's control groups, of either version."""
    found: list[Path] = []
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, path = line.split(":", 2)
        root = Path("/sys/fs/cgroup") / ("memory" if "memory" in controllers.split(",") else "") / path.lstrip("/")
        names = ("memory.max", "memory.current", "memory.limit_in_bytes", "memory.usage_in_bytes", "memory.high")
        found.extend(root / name for name in names if (root / name).exists())
    return found


def main() -> None:
    bound, asked = int(sys.argv[1]), int(sys.argv[2])
    log.info("MB_JOB_MEMORY_BYTES=%s", os.environ.get("MB_JOB_MEMORY_BYTES"))
    log.info("%s", Path("/proc/self/cgroup").read_text().strip())
    for file in cgroup_files():
        log.info("%s: %s", file, file.read_text().strip())
    log.info("physical: %d bytes", os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    for name in ("RLIMIT_DATA", "RLIMIT_AS", "RLIMIT_RSS", "RLIMIT_STACK", "RLIMIT_MEMLOCK"):
        log.info("%s: %s", name, resource.getrlimit(getattr(resource, name)))
    bound = bound or int(os.environ["MB_JOB_MEMORY_BYTES"])
    _, hard = resource.getrlimit(resource.RLIMIT_DATA)
    resource.setrlimit(resource.RLIMIT_DATA, (bound, hard))
    log.info("bounded at %d bytes; asking for %d", bound, asked)
    try:
        array = np.empty(asked, np.uint8)
    except MemoryError as error:
        log.info("MemoryError: %s", error)
    else:
        array[:: 1 << 16] = 1
        log.info("granted and touched")
        del array
    for device in krn.devices():
        x = krn.tensor(np.arange(1 << 20, dtype=np.float32), device=device)
        out = krn.empty(x.shape, dtype=T.f32, device=device)
        double(x, out)
        log.info("%s under the bound: %s", device, float(out.numpy()[-1]))


if __name__ == "__main__":
    main()
