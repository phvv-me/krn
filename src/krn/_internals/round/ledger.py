"""The append-only ledger of attempts: each assignment, submission, settlement and end, replayed on restart."""

import fcntl
import json
import os
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, replace
from enum import StrEnum, auto
from pathlib import Path

from krn._internals.dataclass import value


class Kind(StrEnum):
    """What one ledger line records about an attempt."""

    ASSIGNED = auto()
    INTENT = auto()
    SUBMITTED = auto()
    UNCERTAIN = auto()
    SETTLED = auto()
    ACCEPTED = auto()
    REJECTED = auto()
    RELEASED = auto()
    REVIEWED = auto()
    RETAINED = auto()


ENDED = frozenset({Kind.ACCEPTED, Kind.REJECTED, Kind.RELEASED})


class LedgerError(RuntimeError):
    """A ledger line that cannot be replayed: the file is damaged, so the round stops rather than guessing."""


@value
class Event:
    """One ledger line: when it was written, what it records, the task and attempt it concerns, and its details."""

    at: str
    kind: Kind
    task: str
    attempt: str
    data: dict[str, str | list[str]]

    @classmethod
    def parse(cls, line: str) -> Event:
        record = json.loads(line)
        return cls(
            at=record["at"],
            kind=Kind(record["kind"]),
            task=record["task"],
            attempt=record["attempt"],
            data=record["data"],
        )

    def line(self) -> str:
        return json.dumps(asdict(self), sort_keys=True) + "\n"


def _text(event: Event, key: str) -> str:
    value = event.data[key]
    if not isinstance(value, str):
        raise LedgerError(f"{event.attempt}: {key} must be text")
    return value


def _texts(event: Event, key: str) -> tuple[str, ...]:
    value = event.data[key]
    if not isinstance(value, list):
        raise LedgerError(f"{event.attempt}: {key} must be a list")
    return tuple(value)


@value
class Attempt:
    """One attempt as the ledger replays it: what it holds, how far it got, and when it must report."""

    task: str
    token: str
    snapshot: str
    worker: str
    files: tuple[str, ...]
    devices: tuple[str, ...]
    state: Kind
    handle: str
    deadline: str

    @property
    def live(self) -> bool:
        return self.state not in ENDED

    @classmethod
    def replay(cls, event: Event, previous: Attempt | None) -> Attempt:
        if event.kind is Kind.ASSIGNED:
            return cls(
                task=event.task,
                token=event.attempt,
                snapshot=_text(event, "snapshot"),
                worker=_text(event, "worker"),
                files=_texts(event, "files"),
                devices=_texts(event, "devices"),
                state=Kind.ASSIGNED,
                handle="",
                deadline=_text(event, "deadline"),
            )
        if previous is None:
            raise LedgerError(f"{event.attempt} has a {event.kind} line before its assignment")
        handle = _text(event, "handle") if "handle" in event.data else previous.handle
        return replace(previous, state=event.kind, handle=handle)


@value
class Ledger:
    """JSON lines at `path`, each written whole and flushed to disk; the state is what replaying every line gives."""

    path: Path

    @contextmanager
    def exclusive(self) -> Generator[None]:
        """Hold an flock on the ledger across one read-check-write, so two processes never pass the same check."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def append(self, event: Event) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(event.line())
            handle.flush()
            os.fsync(handle.fileno())

    def events(self) -> list[Event]:
        if not self.path.is_file():
            return []
        return [Event.parse(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def attempts(self) -> dict[str, Attempt]:
        """The attempts as the lines replay them; reviews and retentions change no attempt, so they are not replayed."""
        attempts: dict[str, Attempt] = {}
        for event in self.events():
            if event.kind not in {Kind.REVIEWED, Kind.RETAINED}:
                attempts[event.attempt] = Attempt.replay(event, attempts.get(event.attempt))
        return attempts
