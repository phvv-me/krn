from collections.abc import Sequence
from itertools import islice
from types import CodeType

from .._internals.dataclass import value
from ..errors import DiagnosticsLostError, KernelErrorGroup, LaunchOrigin

_SATURATED = "the device counter wrapped past 2^32 - 1 failures, so the count is a lower bound"


def origin_at(code: CodeType, offset: int, kernel: str, target: str, geometry: str) -> LaunchOrigin:
    """The origin of a launch whose call is at bytecode `offset` of `code`; the line is read here, on failure only."""
    return LaunchOrigin(
        kernel=kernel,
        target=target,
        file=code.co_filename,
        line=next(islice(code.co_positions(), offset // 2, None))[0],
        geometry=geometry,
    )


def located(failure: Exception, origin: LaunchOrigin) -> Exception:
    """The failure of a launch with the note naming where it was launched, and the origin of a group."""
    failure.add_note(origin.note())
    if isinstance(failure, KernelErrorGroup):
        failure.origin = origin
    return failure


@value
class Member:
    """One distinct failure: its rebuilt exception, how many lanes raised it, and up to a few of those lanes."""

    error: Exception
    multiplicity: int
    lanes: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if self.multiplicity < 1:
            raise ValueError(f"a member occurs at least once, not {self.multiplicity} times")


def assemble(
    kernel: str,
    members: Sequence[Member],
    *,
    observed: int | None,
    lost: int | None,
    capacity: int,
) -> Exception | None:
    """The exception a launch raises, given its distinct failures and the counts the device reported."""
    total = sum(member.multiplicity for member in members)
    if lost is not None and lost < 0:
        raise ValueError(f"lost failures cannot be negative, not {lost}")
    if observed is None and lost is not None:
        raise ValueError(f"lost is {lost} but the observed count it belongs to is unknown")
    if observed is not None and observed < total:
        raise ValueError(f"observed {observed} is fewer than the {total} failures of the members")
    if observed is not None and lost is not None and observed != total + lost:
        raise ValueError(f"observed {observed} is not the {total} members plus {lost} lost failures")
    if observed == 0 and lost == 0:
        return None
    if len(members) == 1 and members[0].multiplicity == 1 and lost == 0:
        return members[0].error
    exceptions = [member.error for member in members]
    multiplicities = [member.multiplicity for member in members]
    if lost != 0:
        exceptions.append(DiagnosticsLostError(lost, capacity=capacity, reason=_SATURATED))
        multiplicities.append(1)
    return KernelErrorGroup(kernel, exceptions, multiplicities)
