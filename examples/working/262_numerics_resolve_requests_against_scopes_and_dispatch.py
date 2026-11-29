"""
A matrix product realizes the strongest guarantee its scope and request both allow, and refuses what no route gives

A scope sets a default and an operation may ask for more, but never for less: a native request inside a repeatable or
portable scope is refused by name. An inner scope replaces an outer scope's value and still keeps an operation's
explicit request. A REPEATABLE request selects a candidate that guarantees repeatable bits, and a PORTABLE request,
which no candidate gives on these devices, is refused with each candidate's reason. Not shown: the cache keys of NATIVE
and REPEATABLE problems and a stored winner that is not reused under another guarantee, since the tuning database is
empty here, and the NVIDIA candidates that declare repeatable reductions.

Milestone: 2
Topics: operation requirements, scope precedence, realized guarantee, dispatch refusal, explain_matmul
Needs: 620_dense_call_the_vendor_matmul_when_faster
"""

import logging

import numpy as np

import krn
from krn import Reproducibility, configure, lib
from krn.compiler.resolve import OperationRequirement
from krn.errors import SettingError
from krn.lang.apple.mps import CANDIDATES as MPS
from krn.lang.nv.cublaslt import CANDIDATES as CUBLASLT
from krn.lib.candidates import MatmulCandidate, NoCandidate

log = logging.getLogger("262_numerics_resolve_requests_against_scopes_and_dispatch")


def vendor_candidate(device: krn.host.Device) -> MatmulCandidate | None:
    """The vendor matmul that the device's target names: MPS on Apple, cuBLASLt on NVIDIA, none on a CPU here."""
    return next((c for c in (*MPS, *CUBLASLT) if c.name in device.target.libraries), None)


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    a = krn.tensor(np.ones((8, 8), np.float32), device=device)
    vendor = vendor_candidate(device)
    named = vendor.name if vendor is not None else "ours"  # a CPU here lists only ours

    native = lib.explain_matmul(a, a)
    assert native.guarantee is Reproducibility.NATIVE, native
    log.info("%s the default plans %s with a %s guarantee", level, native.algorithm, native.guarantee)

    with configure(reproducibility=Reproducibility.REPEATABLE):
        scoped = lib.explain_matmul(a, a)
        assert scoped.guarantee is Reproducibility.REPEATABLE, scoped
        try:
            lib.explain_matmul(a, a, requirement=OperationRequirement(reproducibility=Reproducibility.NATIVE))
        except SettingError as error:
            assert "native" in str(error) and "repeatable" in str(error), str(error)
            log.info("%s a NATIVE request inside a REPEATABLE scope is refused: %s", level, error)
        else:
            raise AssertionError("a NATIVE request was honored inside a REPEATABLE scope")
        with configure(reproducibility=Reproducibility.NATIVE):
            inner = lib.explain_matmul(
                a, a, requirement=OperationRequirement(reproducibility=Reproducibility.REPEATABLE)
            )
            inner_default = lib.explain_matmul(a, a)
        assert inner.guarantee is Reproducibility.REPEATABLE, inner
        assert inner_default.guarantee is Reproducibility.NATIVE, inner_default
    log.info(
        "%s REPEATABLE plans %s; an inner NATIVE scope keeps the explicit REPEATABLE request and drops the default",
        level,
        scoped.algorithm,
    )

    try:
        with configure(reproducibility=Reproducibility.PORTABLE):
            lib.explain_matmul(a, a)
    except NoCandidate as error:
        assert "ours guarantees native, repeatable" in str(error), str(error)
        assert f"{named} guarantees native" in str(error), str(error)
        log.info("%s a PORTABLE scope with no portable candidate is refused, each reason named: %s", level, error)
    else:
        raise AssertionError("a PORTABLE matmul found a candidate on these devices")

    try:
        with configure(reproducibility=Reproducibility.PORTABLE):
            lib.explain_matmul(a, a, requirement=OperationRequirement(reproducibility=Reproducibility.NATIVE))
    except (NoCandidate, SettingError) as error:
        assert "native" in str(error) and "portable" in str(error), str(error)
        log.info("%s a NATIVE request inside a PORTABLE scope is refused by name: %s", level, error)
    else:
        raise AssertionError("a NATIVE request was honored inside a PORTABLE scope")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
