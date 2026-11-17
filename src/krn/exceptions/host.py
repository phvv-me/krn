"""Host delivery: the kernel's failures as the exceptions it raised, with where they came from as notes.

deliver is the one host path a launch's failures take: equal failures become one member, each member is rebuilt once,
and the launch raises what assemble returns for them.
"""

from collections.abc import Sequence

from .._internals.dataclass import value
from .._internals.records import CAUSE_TRUNCATED, EXPLICIT_CAUSE, SUPPRESS_CONTEXT, Scalar
from .._internals.records.attributes import RAISED
from ..errors import KernelError
from .coalesce import coalesce
from .counts import FailureCounts
from .group import assemble
from .records import ErrorEvent
from .sites import RaiseSite
from .table import ErrorClassTable, importable

_SATURATED = "the device counter wrapped past 2^32 - 1 failures, so the count is a lower bound"


@value
class Raised:
    """Where a kernel raised one failure: its raise site, the lane that raised it, and its logical item when the raise
    sat in an `items` loop."""

    site: RaiseSite
    block: int
    thread: int
    item: int | None = None


def deliver(
    table: ErrorClassTable,
    events: Sequence[ErrorEvent],
    counts: FailureCounts,
    *,
    kernel: str,
    capacity: int,
    tiled: bool,
) -> Exception | None:
    """What a launch raises for its retained failures and their counts: None, one failure bare, or a KernelErrorGroup.

    Equal failures are one member, and its note counts the other lanes that failed identically. A saturated count is
    no count, so the group states neither a total nor a loss. capacity is the retention limit the loss message names.
    tiled is the kernel's, which decides how its failures name where they were raised.
    """
    members = coalesce(events, lambda event: _member(table, event, tiled))
    for member in members:
        if member.multiplicity > 1:
            member.error.add_note(_identical(member.multiplicity - 1))
    return assemble(
        kernel,
        members,
        observed=None if counts.saturated else counts.observed,
        lost=None if counts.saturated else counts.lost,
        capacity=capacity,
        reason=_SATURATED,
    )


def rebuild(table: ErrorClassTable, event: ErrorEvent, *, tiled: bool) -> BaseException:
    """The exception the kernel raised, built as its host class, or a KernelError when that class cannot be rebuilt.

    A constructor that raises anything, not only TypeError, is the same case: the failure becomes the KernelError's
    cause. A BaseException that is not an Exception, such as KeyboardInterrupt, is not the kernel's and propagates.
    """
    error = _construct(table.cls_of(event.class_id), event.site.arguments(event.values), event)
    for note in _notes(event, tiled):
        error.add_note(note)
    setattr(error, RAISED, Raised(site=event.site, block=event.block, thread=event.thread, item=event.item))
    _link(error, table, event, tiled)
    return error


def _construct(cls: type[BaseException], arguments: tuple[Scalar | str, ...], event: ErrorEvent) -> BaseException:
    if not importable(cls):
        return _kernel_error(event, cls, arguments, cause=None)
    try:
        return cls(*arguments)
    except BaseException as failure:
        if not isinstance(failure, Exception):
            raise
        return _kernel_error(event, cls, arguments, cause=failure)


def _link(error: BaseException, table: ErrorClassTable, event: ErrorEvent, tiled: bool) -> None:
    """Chain the rebuilt error to the one it was raised from: as its explicit cause under `from e`, else as its context,
    and with the context suppressed under `from None`. A KernelError keeps its own cause, the failure that stopped the
    rebuild, so its chain goes to its context. A cause the record left its own cause out of is noted."""
    if event.cause is not None:
        cause = rebuild(table, event.cause, tiled=tiled)
        if event.flags & EXPLICIT_CAUSE and error.__cause__ is None:
            error.__cause__ = cause
        else:
            error.__context__ = cause
    elif event.flags & SUPPRESS_CONTEXT:
        error.__suppress_context__ = True
    if event.flags & CAUSE_TRUNCATED:
        error.add_note("earlier context omitted")


def _member(table: ErrorClassTable, event: ErrorEvent, tiled: bool) -> Exception:
    error = rebuild(table, event, tiled=tiled)
    if not isinstance(error, Exception):
        raise error
    return error


def _kernel_error(
    event: ErrorEvent,
    cls: type[BaseException],
    arguments: tuple[Scalar | str, ...],
    cause: Exception | None,
) -> KernelError:
    site = event.site
    class_name = f"{cls.__module__}.{cls.__qualname__}"
    error = KernelError(
        f"{class_name}: {', '.join(str(argument) for argument in arguments)}",
        kernel=site.kernel,
        site=(site.file, site.line),
        class_name=class_name,
        block=event.block,
        thread=event.thread,
        item=event.item,
    )
    error.__cause__ = cause
    return error


def _notes(event: ErrorEvent, tiled: bool) -> list[str]:
    """Where the error was raised: the kernel and its source position, then the logical item when the raise sat in an
    `items` loop, else the block and thread that raised it. A tiled kernel's body is block-cooperative, so its raise
    names the block alone."""
    site = event.site
    where = f"block {event.block}" if tiled else f"block {event.block}, thread {event.thread}"
    return [
        f"raised in kernel {site.kernel} at {site.file}:{site.line}:{site.column}",
        where if event.item is None else f"item {event.item} ({where})",
    ]


def _identical(others: int) -> str:
    return f"{others} other {'lane' if others == 1 else 'lanes'} failed identically"
