"""`coalesce` merges the failures of a launch: equal events become one member, counted, with the first lanes that raised
them. Hypothesis draws events of two raise sites over a few payloads and lanes in any order; the oracle groups the same
events in Python in (block, thread) order and keeps each group's first LANE_SAMPLES lanes, so it shares no code with
the function under test."""

from hypothesis import given, settings
from hypothesis import strategies as st

from krn._internals.records import Scalar, Tag
from krn.exceptions.coalesce import LANE_SAMPLES, coalesce
from krn.exceptions.records import ErrorEvent
from krn.exceptions.sites import RaiseSite

SITES = {
    1: RaiseSite(id=1, kernel="k", file="f.py", line=3, class_id=0, arg_tags=(Tag.INT,)),
    2: RaiseSite(id=2, kernel="k", file="f.py", line=9, class_id=1, arg_tags=(Tag.INT,)),
}


def _event(site_id: int, value: int, block: int, thread: int) -> ErrorEvent:
    site = SITES[site_id]
    return ErrorEvent(site=site, class_id=site.class_id, block=block, thread=thread, values=(value,))


def _describe(event: ErrorEvent) -> str:
    return f"site {event.site.id} class {event.class_id} value {event.values[0]}"


def _events() -> st.SearchStrategy[list[ErrorEvent]]:
    lane = st.tuples(st.integers(0, 3), st.integers(0, 63))
    event = st.builds(
        lambda site, value, where: _event(site, value, *where),
        st.sampled_from(sorted(SITES)),
        st.integers(-2, 2),
        lane,
    )
    return st.lists(event, min_size=0, max_size=120)


def _oracle(events: list[ErrorEvent]) -> list[tuple[str, int, tuple[tuple[int, int], ...]]]:
    groups: dict[tuple[int, int, Scalar], list[ErrorEvent]] = {}
    for event in sorted(events, key=lambda e: (e.block, e.thread)):
        groups.setdefault((event.site.id, event.class_id, event.values[0]), []).append(event)
    return [
        (_describe(group[0]), len(group), tuple((e.block, e.thread) for e in group[:LANE_SAMPLES]))
        for group in groups.values()
    ]


@settings(max_examples=200, deadline=None)
@given(_events())
def test_coalesce_counts_every_event_once_and_merges_equal_failures(events: list[ErrorEvent]) -> None:
    members = coalesce(events, lambda event: RuntimeError(_describe(event)))
    assert sum(member.multiplicity for member in members) == len(events)
    assert len({str(member.error) for member in members}) == len(members)


@settings(max_examples=200, deadline=None)
@given(_events())
def test_coalesce_members_match_the_grouping_of_the_events_in_lane_order(events: list[ErrorEvent]) -> None:
    members = coalesce(events, lambda event: RuntimeError(_describe(event)))
    got = [(str(member.error), member.multiplicity, member.lanes) for member in members]
    assert got == _oracle(events)
