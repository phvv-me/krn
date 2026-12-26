"""Equal failures from several lanes are several failures: they arrive as one group that counts every lane

A lane that raises hands the host its exception, and the host merges equal failures into one member. One failure arrives
bare, with its note naming the launch. Two or more arrive as a KernelErrorGroup whose total counts every lane, even when
the lanes are equal and one member stands for all of them: three lanes that raise `negative input -1` give one member
with multiplicity three and a total of three. A capped buffer keeps fewer records than the device counted, and the total
still counts every occurrence the device observed.

Milestone: 1
Topics: identical failures, failure totals, single failures delivered bare, lost records of equal failures
Needs: 306_diagnostics_group_capacity_and_multiplicities
"""

import logging
from functools import partial

import numpy as np

import krn
from krn import Items, grid, host, kernel
from krn import types as T
from krn.errors import DiagnosticsLostError, KernelErrorGroup

log = logging.getLogger("304_diagnostics_identical_failures_count_as_a_group")


@kernel
def fail_negative(x: T.vf32, out: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = 1.0
        if x[i] < 0.0:
            raise ValueError(f"negative input {x[i]:g}")
        out[i] = 2.0


def delivered(device: host.Device, launch: partial) -> BaseException:
    """Runs one launch that must fail at sync, and returns what it raised."""
    try:
        launch()
        device.sync()
    except (ValueError, KernelErrorGroup) as error:
        return error
    raise AssertionError("no failure was delivered")


def main() -> None:
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"

            one = krn.tensor(np.array([1, -1, 2], np.float32))
            out = krn.zeros(3, dtype=T.f32)
            error = delivered(device, partial(fail_negative, one, out, launch=Items(3)))
            assert isinstance(error, ValueError) and not isinstance(error, KernelErrorGroup), error
            assert str(error) == "negative input -1", error
            assert not any("failed identically" in note for note in error.__notes__), error.__notes__
            np.testing.assert_array_equal(out.numpy(), np.array([2, 1, 2], np.float32))
            log.info("%s one failure is delivered bare: %s", level, str(error))

            for lanes in (2, 3, 5):
                values = krn.tensor(np.array([-1.0] * lanes + [2.0], np.float32))
                out = krn.zeros(lanes + 1, dtype=T.f32)
                group = delivered(device, partial(fail_negative, values, out, launch=Items(lanes + 1)))
                assert isinstance(group, KernelErrorGroup), group
                assert group.total_observed == lanes and group.multiplicities == (lanes,), group.multiplicities
                assert group.lost == 0 and group.exact, group
                [member] = group.exceptions
                assert str(member) == "negative input -1", member
                assert any(note.startswith(f"{lanes - 1} other") for note in member.__notes__), member.__notes__
                np.testing.assert_array_equal(out.numpy(), np.array([1.0] * lanes + [2.0], np.float32))
                log.info("%s %d identical failures: one group, total %d", level, lanes, group.total_observed)

            three = krn.tensor(np.array([-1, -1, -1, 2], np.float32))
            with krn.configure(**{"errors.capacity": 1}):
                capped = delivered(device, partial(fail_negative, three, krn.zeros(4, dtype=T.f32), launch=Items(4)))
            assert isinstance(capped, KernelErrorGroup), capped
            assert capped.total_observed == 3 and capped.lost == 2, (capped.total_observed, capped.lost)
            assert capped.multiplicities == (1, 1), capped.multiplicities
            [kept] = [member for member in capped.exceptions if not isinstance(member, DiagnosticsLostError)]
            assert str(kept) == "negative input -1", kept
            [lost] = [member for member in capped.exceptions if isinstance(member, DiagnosticsLostError)]
            assert lost.lost == 2, lost.lost
            log.info(
                "%s capacity 1, three identical failures: total %d, one kept, %d lost",
                level,
                capped.total_observed,
                lost.lost,
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
