"""A kernel that calls `grid.sync()` is refused on a target with no grid barrier, and the refusal names the cooperative
launch it needs

`grid.sync()` needs every block of the grid resident at once, which only a cooperative launch gives, and Metal and the
CPU have no grid barrier. Capture for the device's own target refuses the call with a TargetError that names
`grid.sync`, the cooperative launch it needs, and the remedy after `Instead:`. The same kernel without the barrier
runs on the same device, so the refusal is about the call and not the device. Not shown: the occupancy clause, which
needs a card that can hold the whole grid resident, and this Mac cannot give one.

Milestone: 4
Topics: cooperative groups, grid barriers, admission, target capability refusals
Needs: 430_threads_reduce_and_scan_with_cooperative_groups
"""

import logging

import numpy as np

import krn
from krn import Vector, grid, items, kernel
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("438_threads_refuse_grid_sync_without_a_grid_launch")


@kernel
def copy_then_barrier(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]
    grid.sync()


@kernel
def copy(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]


def main() -> None:
    source = np.arange(16, dtype=np.float32)
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        x, out = krn.tensor(source, device=device), krn.empty((16,), dtype=T.f32, device=device)
        try:
            copy_then_barrier[device](x, out)
        except TargetError as error:
            text = str(error)
            assert "grid.sync" in text and "cooperative launch" in text and "Instead:" in text, text
            log.info("%s grid.sync is refused by name: %s", level, text.splitlines()[0])
        else:
            if device.target.arch.startswith("sm_"):
                log.info("%s grid.sync is admitted on this target", level)
            else:
                raise AssertionError(f"grid.sync was launched on {device.target.arch}, which has no grid barrier")
        copy[device](x, out)
        np.testing.assert_array_equal(out.numpy(), source)
        log.info("%s the same kernel without the barrier agrees with numpy", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
