"""One PTX kernel, assembled by nvJitLink at optimization levels 0 and 3 and launched with the same arguments."""

import ctypes
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
from cuda.bindings import driver
from cuda.core import Device, LaunchConfig, Linker, LinkerOptions, ObjectCode, launch

LENGTH, SHIFT = 5003, 5
LOG = logging.getLogger("repro")
PTX = Path(__file__).with_name("two_loops.ptx")


def expected(values: np.ndarray, order: np.ndarray) -> np.ndarray:
    """What the two loops of the kernel leave, one pass after another."""
    out = np.zeros(LENGTH, np.int32)
    for i in range(LENGTH):
        out[i - SHIFT] -= values[i]
        if SHIFT * i > out[order[i]]:
            out[order[i]] = SHIFT * i
    for i in range(1, LENGTH):
        out[i] = out[i] % 50 + out[i - 1] % 50
    return out


def launched(level: int) -> str:
    """What the kernel leaves when it is assembled at `level`."""
    device = Device(0)
    device.set_current()
    options = LinkerOptions(arch="sm_120a", optimization_level=level)
    kernel = Linker(ObjectCode.from_ptx(PTX.read_bytes()), options=options).link("cubin").get_kernel("two_loops")
    rng = np.random.default_rng(0)
    values, order = rng.integers(-3, 9, LENGTH).astype(np.int32), rng.permutation(LENGTH).astype(np.int32)
    found, stream = np.zeros(LENGTH, np.int32), device.create_stream()
    held = [device.allocate(found.nbytes, stream=stream) for _ in range(3)]
    for buffer, array in zip(held, (values, order, found), strict=True):
        driver.cuMemcpyHtoD(int(buffer.handle), array.ctypes.data, array.nbytes)
    vector = [ctypes.c_int64(each) for each in (LENGTH, 1, 0)]
    numbers = [ctypes.c_int64(SHIFT), ctypes.c_int64(0)]
    launch(stream, LaunchConfig(grid=1, block=1), kernel, held[0], *vector, held[1], *vector, *numbers, held[2], *vector)
    stream.sync()
    driver.cuMemcpyDtoH(found.ctypes.data, int(held[2].handle), found.nbytes)
    return "right" if (found == expected(values, order)).all() else "wrong"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if sys.argv[1:]:
        LOG.info("%s", launched(int(sys.argv[1])))
        raise SystemExit
    for level in ("0", "3"):
        done = subprocess.run([sys.executable, __file__, level], capture_output=True, text=True, check=False)
        errors = [line for line in done.stderr.splitlines() if "CUDA_ERROR" in line]
        LOG.info("optimization level %s: %s", level, errors[0].strip() if errors else done.stderr.strip())
