from collections.abc import Callable, Iterable
from operator import attrgetter

from .._internals.records import slot_word
from .group import Member
from .records import ErrorEvent

LANE_SAMPLES = 4

type _Key = tuple[int, int, int, tuple[int, ...], tuple[int, int, tuple[int, ...]] | None]


def coalesce(events: Iterable[ErrorEvent], build: Callable[[ErrorEvent], Exception]) -> list[Member]:
    """The members of the failures in events. build rebuilds the exception of a member from its first event."""
    groups: dict[_Key, list[ErrorEvent]] = {}
    for event in sorted(events, key=attrgetter("block", "thread")):
        groups.setdefault(_key(event), []).append(event)
    return [
        Member(
            error=build(group[0]),
            multiplicity=len(group),
            lanes=tuple((event.block, event.thread) for event in group[:LANE_SAMPLES]),
        )
        for group in groups.values()
    ]


def _key(event: ErrorEvent) -> _Key:
    cause = event.cause
    return (
        event.site.id,
        event.class_id,
        event.flags,
        _words(event),
        None if cause is None else (cause.site.id, cause.class_id, _words(cause)),
    )


def _words(event: ErrorEvent) -> tuple[int, ...]:
    return tuple(slot_word(kind, value) for kind, value in zip(event.site.kinds, event.values, strict=True))
