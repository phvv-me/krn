"""A repeatable request filters out a vendor candidate that guarantees only native bits, and an inner requirement
overrides an outer scope

A matrix product lists its candidates for the scope in force. A vendor library that guarantees only native bits is kept
under NATIVE, where the Apple GPU plans it, and refused under REPEATABLE with its guarantee named, so the dispatcher
never picks it for a repeatable request. Our kernel guarantees both, so it runs in either scope. An operation's own
requirement is stronger than the scope around it: inside a NATIVE scope a REPEATABLE requirement still plans a
repeatable route, and without it the same call plans native. The algorithm the plan names is checked, not only the
guarantee.

Milestone: 6
Topics: candidate filter by guarantee, user library filter, realized algorithm, inner requirement over outer scope
Needs: 262_numerics_resolve_requests_against_scopes_and_dispatch
"""

import logging

import numpy as np

import krn
from krn import Reproducibility, configure, lib
from krn.compiler.resolve import OperationRequirement
from krn.errors import TargetError

log = logging.getLogger("216_numerics_requirements_filter_candidates_by_guarantee")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    a = krn.tensor(np.ones((8, 8), np.float32), device=device)

    with configure(lib=krn.Lib(matmul="ours"), reproducibility=Reproducibility.REPEATABLE):
        ours = lib.explain_matmul(a, a)
    assert ours.algorithm == "ours" and ours.guarantee is Reproducibility.REPEATABLE, ours
    log.info("%s our kernel plans %s with a %s guarantee under REPEATABLE", level, ours.algorithm, ours.guarantee)

    with configure(lib=krn.Lib(matmul="vendor")):
        try:
            vendor = lib.explain_matmul(a, a)
        except TargetError as error:
            assert device.target.arch != "apple_m4", str(error)  # the Apple GPU plans its vendor library
            log.info("%s the vendor library is refused under NATIVE on this device: %s", level, str(error)[:120])
        else:
            assert device.target.arch == "apple_m4", vendor
            assert vendor.algorithm == "mps" and vendor.guarantee is Reproducibility.NATIVE, vendor
            log.info(
                "%s NATIVE plans the vendor library %s with a %s guarantee", level, vendor.algorithm, vendor.guarantee
            )

    with configure(lib=krn.Lib(matmul="vendor"), reproducibility=Reproducibility.REPEATABLE):
        try:
            lib.explain_matmul(a, a)
        except TargetError as error:
            assert "mps guarantees native, not reproducibility=repeatable" in str(error), str(error)
            log.info("%s REPEATABLE refuses the vendor library by its guarantee: %s", level, str(error)[:160])
        else:
            raise AssertionError("a vendor library that guarantees native was planned for a repeatable request")

    with configure(reproducibility=Reproducibility.REPEATABLE), configure(reproducibility=Reproducibility.NATIVE):
        inner = lib.explain_matmul(a, a, requirement=OperationRequirement(reproducibility=Reproducibility.REPEATABLE))
        default = lib.explain_matmul(a, a)
    assert inner.algorithm == "ours" and inner.guarantee is Reproducibility.REPEATABLE, inner
    assert default.guarantee is Reproducibility.NATIVE, default
    log.info(
        "%s an inner REPEATABLE requirement plans %s under a NATIVE scope; the same call without it plans %s",
        level,
        inner.algorithm,
        default.algorithm,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
