from collections.abc import Sequence
from operator import attrgetter

from ..errors import KernelError, KernelErrorGroup
from .records import ErrorEvent
from .table import ErrorClassTable, importable


def deliver(
    table: ErrorClassTable, events: Sequence[ErrorEvent], lost: int, *, kernel: str, capacity: int, tiled: bool
) -> Exception:
    """What a launch raises for its retained failures: the one failure bare, else a KernelErrorGroup of the distinct
    ones, equal failures of several lanes counted once each."""
    groups: dict[tuple[int, str], list[ErrorEvent]] = {}
    for event in sorted(events, key=attrgetter("block", "thread")):
        groups.setdefault((event.site.id, repr(event.values)), []).append(event)
    failures = [rebuild(table, same[0], tiled=tiled) for same in groups.values()]
    counts = [len(same) for same in groups.values()]
    if lost == 0 and counts == [1]:
        return failures[0]
    for failure, others in zip(failures, (count - 1 for count in counts), strict=True):
        if others:
            failure.add_note(f"{others} other {'lane' if others == 1 else 'lanes'} failed identically")
    group = KernelErrorGroup(kernel, failures, counts, lost=lost)
    if lost:
        group.add_note(f"{lost} more failures were not recorded (errors.capacity={capacity})")
    return group


def rebuild(table: ErrorClassTable, event: ErrorEvent, *, tiled: bool) -> Exception:
    """The exception the kernel raised, with notes of its source position and of the logical item when the raise sat in
    an `items` loop, else of the block and thread that raised it."""
    error, site = _construct(table, event), event.site
    where = f"block {event.block}" if tiled else f"block {event.block}, thread {event.thread}"
    error.add_note(f"raised in kernel {site.kernel} at {site.file}:{site.line}:{site.column}")
    error.add_note(where if event.item is None else f"item {event.item} ({where})")
    return error


def refused(table: ErrorClassTable, event: ErrorEvent) -> Exception:
    """The exception of a check that the host made before the launch, so that no lane raised it."""
    error, site = _construct(table, event), event.site
    error.add_note(f"raised in kernel {site.kernel} at {site.file}:{site.line}:{site.column}, before its launch")
    return error


def _construct(table: ErrorClassTable, event: ErrorEvent) -> Exception:
    """The error as its host class, or a KernelError when no other name finds that class."""
    cls, arguments = table.classes[event.class_id], event.site.arguments(event.values)
    if issubclass(cls, Exception) and importable(cls):
        return cls(*arguments)
    return KernelError(f"{cls.__module__}.{cls.__qualname__}: {', '.join(map(str, arguments))}")
