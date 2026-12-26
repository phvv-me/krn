"""
The written order of a float sum is the order that runs, and the portable table names the operations that promise bits

The kernel adds three float64 values in two written orders, and the two results differ: (a + b) + c keeps the 1.0 that
a + (b + c) rounds away. The order runs as written, so a CPU target gives [1.0, 0.0], while this Mac's GPU refuses
float64 by name at launch. The portable table lists the operations that give the same bits on every target that has
measured its float32 subnormal behavior and does not flush it: the CPU qualifies, the Apple GPU flushes subnormal add
and so does not, and transcendental functions are absent altogether. Not shown: the sm_90a row, where the item expects
portable and the table, which needs measured denormal data, says no; that disagreement is recorded as a finding, not
asserted here.

Milestone: 2
Topics: written evaluation order, float64 refusal, portable operations, denormal flush, covers
Needs: 237_numerics_scatter_order_decides_float_bits
"""

import logging

import numpy as np

import krn
from krn import Items, T, grid, kernel
from krn.compiler.dtypes import F32
from krn.errors import TargetError
from krn.facts.portability import PORTABLE
from krn.facts.targets import Target

log = logging.getLogger("267_numerics_written_order_and_the_portable_table")


@kernel
def written_orders(a: T.vf64, b: T.vf64, c: T.vf64, out: T.vf64) -> None:
    if grid.thread_rank() == 0:
        out[0] = (a[0] + b[0]) + c[0]
        out[1] = a[0] + (b[0] + c[0])


def main() -> None:
    for device in krn.devices():
        check_order(device)
    check_table()


def check_order(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        a, b, c = (np.array([value], np.float64) for value in (1e16, -1e16, 1.0))
        out = np.zeros(2, np.float64)
        if device.target.vendor == "apple":
            try:
                written_orders(a, b, c, out, launch=Items(1))
            except TargetError as error:
                assert "f64" in str(error), str(error)
                log.info("%s float64 is refused by name at launch: %s", level, error)
            else:
                raise AssertionError("float64 ran on the Apple GPU")
            return
        written_orders(a, b, c, out, launch=Items(1))
        np.testing.assert_array_equal(out, np.array([1.0, 0.0]))
        log.info("%s the written orders give %s: the order runs as written", level, out.tolist())


def check_table() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        covered = PORTABLE["add"].covers(F32, device.target)
        log.info("%s the portable table covers add on f32: %s", level, covered)
        assert covered is (device.target.vendor != "apple"), device.target.arch
    assert PORTABLE["add"].covers(F32, Target.of("avx512")), "avx512 has measured denormal data and no flush"
    assert not PORTABLE["add"].covers(F32, Target.of("gfx942")), "AMD flush data is unmeasured"
    assert "exp" not in PORTABLE and "log" not in PORTABLE, "transcendental functions are not portable"
    log.info("[inspect] the table names %s and leaves transcendental functions out", ", ".join(sorted(PORTABLE)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
