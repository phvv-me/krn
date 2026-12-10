"""A launch's failures arrive as one group: total occurrences, bounded retained records and their multiplicities

Every failing lane counts toward `total_observed`, even when its record does not fit. `errors.capacity` bounds how many
records the device keeps: a launch with five failures and a capacity of two delivers two members and one
`DiagnosticsLostError` that counts the three records it could not keep. Equal failures from several lanes form one
member with a multiplicity, and its note says how many other lanes failed the same way. Each failing lane keeps the
write it made before its raise, so the outputs show exactly which lanes failed.

Milestone: 1
Topics: diagnostic capacity, lost diagnostics, multiplicities, failure groups, partial outputs
Needs: 160_language_recover_lanes_with_device_exceptions
"""

import logging
from functools import partial

import numpy as np

import krn
from krn import Items, grid, host, kernel
from krn import types as T
from krn.errors import DiagnosticsLostError, KernelErrorGroup

log = logging.getLogger("306_diagnostics_group_capacity_and_multiplicities")


@kernel
def fail_negative(x, out) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = 1.0
        if x[i] < 0.0:
            raise ValueError(f"negative input {x[i]:g}")
        out[i] = 2.0


def grouped(device: host.Device, launch: partial) -> KernelErrorGroup:
    """Runs one launch that must deliver a group of failures at sync, and returns the group."""
    try:
        launch()
        device.sync()
    except KernelErrorGroup as group:
        return group
    raise AssertionError("no KernelErrorGroup was delivered")


def main() -> None:
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"

            five = krn.tensor(np.array([-1, -2, -3, -4, -5], np.float32))
            out = krn.zeros(5, dtype=T.f32)
            with krn.configure(**{"errors.capacity": 2}):
                group = grouped(device, partial(fail_negative, five, out, launch=Items(5)))
            assert group.total_observed == 5, group.total_observed
            assert group.lost == 3, group.lost
            lost = [member for member in group.exceptions if isinstance(member, DiagnosticsLostError)]
            assert len(lost) == 1 and lost[0].lost == 3, group.exceptions
            kept = [member for member in group.exceptions if isinstance(member, ValueError)]
            assert len(kept) == 2, group.exceptions
            np.testing.assert_array_equal(
                out.numpy(), np.ones(5, np.float32)
            )  # every failing lane kept its first write
            log.info(
                "%s capacity 2, five failures: total %d, two kept, %d lost", level, group.total_observed, group.lost
            )

            two = krn.tensor(np.array([-1, -2], np.float32))
            with krn.configure(**{"errors.capacity": 1}):
                group = grouped(device, partial(fail_negative, two, krn.zeros(2, dtype=T.f32), launch=Items(2)))
            assert group.total_observed == 2 and group.lost == 1, (group.total_observed, group.lost)
            assert len(group.exceptions) == 2 and len(group.multiplicities) == 2, group.exceptions
            log.info("%s capacity 1, two failures: one member kept, lost %d", level, group.lost)

            repeated = krn.tensor(np.array([-1, -1, -1, -2], np.float32))
            group = grouped(
                device,
                partial(fail_negative, repeated, krn.zeros(4, dtype=T.f32), launch=Items(4)),
            )
            assert group.total_observed == 4, group.total_observed
            members = {
                str(member): (member, count)
                for member, count in zip(group.exceptions, group.multiplicities, strict=True)
            }
            assert set(members) == {"negative input -1", "negative input -2"}, set(members)
            assert members["negative input -1"][1] == 3 and members["negative input -2"][1] == 1, members
            assert "2 other lanes failed identically" in members["negative input -1"][0].__notes__, members
            log.info(
                "%s equal failures form one member: -1 x3 (%s), -2 x1", level, members["negative input -1"][0].__notes__
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
