"""Admission of each allocation class on one device: a class its access does not confirm is refused before any driver
call, and every class that reaches the driver is recorded with what its round trip returned."""

from collections.abc import Callable, Mapping
from enum import StrEnum, auto

from krn._internals.dataclass import value

from ..errors import HardwareError
from ..hw.devices.base import Allocation, MemoryAccess, allocation_instead


class Outcome(StrEnum):
    """ADMITTED only when the round trip ran to the end and returned the host's values. UNSUPPORTED is an access fact
    that says the class is absent. UNPROBED is a fact the access did not measure (None), or a class the access admits
    with no round trip in krn yet; it is never read as hardware lacking it."""

    ADMITTED = auto()
    FAULTED = auto()
    MISMATCH = auto()
    UNPROBED = auto()
    UNSUPPORTED = auto()


@value
class AllocationProbe:
    """One allocation class and its outcome; `detail` names the refusal, the driver's error or the wrong values."""

    allocation: Allocation
    outcome: Outcome
    detail: str = ""


def probe_allocations(
    access: MemoryAccess, target: str, round_trips: Mapping[Allocation, Callable[[], None]]
) -> tuple[AllocationProbe, ...]:
    """One record per allocation class, in declaration order.

    A round trip signals wrong values with AssertionError, a refusal by the hardware with HardwareError and a driver
    error, a page fault included, with RuntimeError; each is recorded, never passed over.
    """
    return tuple(_probe(allocation, access, target, round_trips.get(allocation)) for allocation in Allocation)


def _probe(
    allocation: Allocation, access: MemoryAccess, target: str, round_trip: Callable[[], None] | None
) -> AllocationProbe:
    try:
        access.require_allocation(allocation, target)
    except HardwareError as error:
        facts = access.allocation_facts(allocation)
        unknown = None in facts and False not in facts
        outcome = Outcome.UNPROBED if unknown else Outcome.UNSUPPORTED
        return AllocationProbe(allocation=allocation, outcome=outcome, detail=str(error))
    if round_trip is None:
        instead = allocation_instead(allocation)
        detail = f"krn writes no round trip for {allocation} memory on {target} yet. Instead: {instead}"
        return AllocationProbe(allocation=allocation, outcome=Outcome.UNPROBED, detail=detail)
    try:
        round_trip()
    except AssertionError as error:
        return AllocationProbe(allocation=allocation, outcome=Outcome.MISMATCH, detail=str(error))
    except HardwareError as error:
        return AllocationProbe(allocation=allocation, outcome=Outcome.UNSUPPORTED, detail=str(error))
    except RuntimeError as error:
        return AllocationProbe(
            allocation=allocation, outcome=Outcome.FAULTED, detail=f"{type(error).__name__}: {error}"
        )
    return AllocationProbe(allocation=allocation, outcome=Outcome.ADMITTED)
