"""A repeatable request filters out a vendor candidate that guarantees only native bits, and an inner requirement
overrides an outer scope

A matrix product lists its candidates for the scope in force. A vendor library that guarantees only native bits is kept
under NATIVE, where its device plans it, and refused under REPEATABLE with its guarantee named, so the dispatcher
never picks it for a repeatable request. A vendor library that also guarantees repeatable bits is planned under
REPEATABLE, as cuBLASLt is on NVIDIA. Our kernel guarantees both, so it runs in either scope. An operation's own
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
from krn.lang.nv.cublaslt import CANDIDATES as CUBLASLT

log = logging.getLogger("216_numerics_requirements_filter_candidates_by_guarantee")


def vendor_bodies(device: krn.host.Device) -> tuple[frozenset[str], frozenset[Reproducibility]] | None:
    """The names of the vendor matmuls the device's target has, and the bits they guarantee: cuBLASLt on NVIDIA, the
    Neural Engine, MPS and MPSGraph on an Apple GPU, which guarantee the device's own bits, and none on a CPU."""
    if candidate := next((c for c in CUBLASLT if c.name in device.target.libraries), None):
        return frozenset({candidate.name}), candidate.guarantees
    if names := device.target.libraries & {"npu", "mps", "mpsgraph"}:
        return frozenset(names), frozenset({Reproducibility.NATIVE})
    return None


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    a = krn.tensor(np.ones((8, 8), np.float32), device=device)
    vendor = vendor_bodies(device)

    with configure(lib=krn.Lib(matmul="ours"), reproducibility=Reproducibility.REPEATABLE):
        ours = lib.explain_matmul(a, a)
    assert ours.algorithm == "ours" and ours.guarantee is Reproducibility.REPEATABLE, ours
    log.info("%s our kernel plans %s with a %s guarantee under REPEATABLE", level, ours.algorithm, ours.guarantee)

    with configure(lib=krn.Lib(matmul="vendor")):
        for reproducibility in (Reproducibility.NATIVE, Reproducibility.REPEATABLE):
            with configure(reproducibility=reproducibility):
                try:
                    plan = lib.explain_matmul(a, a)
                except TargetError as error:
                    assert vendor is None or reproducibility not in vendor[1], str(error)
                    assert vendor is None or any(f"{name} guarantees" in str(error) for name in vendor[0]), str(error)
                    log.info("%s %s refuses the vendor library: %s", level, reproducibility, str(error)[:160])
                else:
                    assert vendor is not None and reproducibility in vendor[1], plan
                    assert plan.algorithm in vendor[0] and plan.guarantee is reproducibility, plan
                    log.info(
                        "%s %s plans the vendor library %s with a %s guarantee",
                        level,
                        reproducibility,
                        plan.algorithm,
                        plan.guarantee,
                    )

    with configure(reproducibility=Reproducibility.REPEATABLE), configure(reproducibility=Reproducibility.NATIVE):
        inner = lib.explain_matmul(a, a, requirement=OperationRequirement(reproducibility=Reproducibility.REPEATABLE))
        default = lib.explain_matmul(a, a)
    with configure(reproducibility=Reproducibility.REPEATABLE):
        scoped = lib.explain_matmul(a, a)
    assert inner.algorithm == scoped.algorithm and inner.guarantee is Reproducibility.REPEATABLE, inner
    assert default.guarantee is Reproducibility.NATIVE, default
    log.info(
        "%s an inner REPEATABLE requirement plans %s under a NATIVE scope, as a REPEATABLE scope does; the same call "
        "without it plans %s",
        level,
        inner.algorithm,
        default.algorithm,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
