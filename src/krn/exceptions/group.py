"""The failures of one launch as Python exceptions: one failure raised bare, or a counted KernelErrorGroup.

A launch with exactly one actual failure raises that failure itself. Several failures, or a failure whose count is not
known exactly, raise a KernelErrorGroup: each distinct failure once with the occurrences it stands for, and a
DiagnosticsLostError member for the failures that were not retained. Totals count occurrences, never retained samples.
"""

from collections.abc import Sequence
from itertools import islice
from types import CodeType

from krn._internals.dataclass import value
from krn._internals.records.attributes import LAUNCH
from krn.errors import LAUNCHED, DiagnosticsLostError, KernelErrorGroup, LaunchOrigin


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
    """The failure of a launch with the note naming where it was launched, and the origin of a group.

    Each failure also carries the origin as LAUNCH, so krn.debug.locate reads the launch line without parsing notes.
    """
    failure.add_note(origin.note())
    members: Sequence[BaseException] = (failure,)
    if isinstance(failure, KernelErrorGroup):
        failure.origin = origin
        members = failure.exceptions
    for member in members:
        setattr(member, LAUNCH, origin)
    return failure


def reaches_caller(error: BaseException) -> bool:
    """Whether error is a launch's failure as delivered, which always carries the note naming its launch site."""
    return any(note.startswith(LAUNCHED) for note in getattr(error, "__notes__", ()))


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
    origin: LaunchOrigin | None = None,
    reason: str = "the device did not report the count of its failures",
) -> Exception | None:
    """The exception a launch raises, given its distinct failures and the counts the device reported.

    observed: every failure the device counted, or None when that count is unknown or only a lower bound. lost: the
    failures not retained, or None when unknown; it is None whenever observed is None. capacity: the retention limit
    the loss message names. reason: why the count is unknown. Returns None when nothing failed, the member's own error
    for one failure that occurred once with no lost record (a repeat is noted on it by the caller), and a
    KernelErrorGroup otherwise, so n failures that are equal still count n.
    """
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
        exceptions.append(DiagnosticsLostError(lost, capacity=capacity, reason=reason))
        multiplicities.append(1)
    return KernelErrorGroup(kernel, exceptions, multiplicities, origin=origin)
