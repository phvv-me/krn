"""The one authority on assignments: which ready tasks are free, and which attempts may take their files and devices."""

import logging
import re
import sys
from datetime import UTC, datetime, timedelta
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Annotated, NoReturn

import cyclopts

from krn._internals.dataclass import value

from .ledger import Attempt, Event, Kind, Ledger
from .roadmap import FOLDER, Item, Roadmap
from .snapshot import ROOT, SNAPSHOT_FILE, Snapshot

LOG = logging.getLogger(__name__)
LEDGER = ROOT.parents[1] / "evidence" / "krn" / "coordination" / "ledger.jsonl"
UNSAFE = frozenset({Kind.INTENT, Kind.SUBMITTED, Kind.UNCERTAIN})
UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}
LedgerOption = Annotated[Path, cyclopts.Parameter(help="ledger file; trials and tests pass a scratch copy")]
RoadmapOption = Annotated[Path, cyclopts.Parameter(help="roadmap folder to read")]


class Refusal(RuntimeError):
    """An assignment or release the ledger does not allow; the message names what holds the path, device or task."""


def _related(path: str, other: str) -> bool:
    """Whether two paths are the same, one lies under the other, or one matches the other as a glob."""
    left, right = path.rstrip("/"), other.rstrip("/")
    return (
        left == right
        or left.startswith(f"{right}/")
        or right.startswith(f"{left}/")
        or fnmatchcase(left, right)
        or fnmatchcase(right, left)
    )


def _same_device(device: str, other: str) -> bool:
    """A card conflicts with itself, and a whole host (reserved for timing) conflicts with every card on it."""
    host, other_host = device.split(":")[0], other.split(":")[0]
    return device == other or (host == other_host and (":" not in device or ":" not in other))


def _duration(text: str) -> timedelta:
    """Parse a deadline such as `90m` or `2h`."""
    match = re.fullmatch(r"(\d+)([smhd])", text)
    if match is None:
        raise Refusal(f"deadline {text} is not a number followed by s, m, h or d")
    return timedelta(**{UNITS[match[2]]: int(match[1])})


def _stamp(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


@value
class Coordinator:
    """Reads the roadmap and the ledger; refuses an assignment that would duplicate work or share a file or device."""

    ledger: Ledger
    roadmap: Roadmap

    def offer(self) -> list[tuple[str, tuple[str, ...]]]:
        """Candidates in roadmap order with their paths, kept when they clear every live attempt and earlier pick."""
        taken = [path for attempt in self._live().values() for path in attempt.files]
        offered = []
        for item in self._candidates():
            files = self.roadmap.files(item)
            if files and not any(_related(path, held) for path in files for held in taken):
                offered.append((item.id, files))
                taken.extend(files)
        return offered

    def unfiled(self) -> list[str]:
        """Candidates that name no file, of their own or through their feature, so they are never offered."""
        return [item.id for item in self._candidates() if not self.roadmap.files(item)]

    def assign(
        self,
        *,
        task: str,
        worker: str,
        snapshot: str,
        files: tuple[str, ...] = (),
        devices: tuple[str, ...] = (),
        deadline: timedelta = timedelta(hours=2),
    ) -> str:
        """Record an attempt of `task` and return its token; refuse, recording nothing, on any clash."""
        with self.ledger.exclusive():
            item = next((each for each in self.roadmap.ready() if each.id == task), None)
            if item is None:
                raise Refusal(f"{task} is not ready")
            if task in self._accepted():
                raise Refusal(f"{task} is already accepted; the manager marks its roadmap item [x]")
            live = self._live()
            if holder := next((attempt for attempt in live.values() if attempt.task == task), None):
                raise Refusal(f"{task} is held by {holder.token}")
            files = files or self.roadmap.files(item)
            if not files:
                raise Refusal(f"{task} needs Files: no path of its own or of its feature")
            self._refuse_shared_files(files, live)
            self._refuse_shared_devices(devices, live)
            number = 1 + sum(
                1
                for attempt in self.ledger.attempts().values()
                if attempt.task == task and attempt.snapshot == snapshot
            )
            token = f"{task}.{snapshot[:8]}.{number}"
            moment = datetime.now(UTC)
            self.ledger.append(
                Event(
                    at=_stamp(moment),
                    kind=Kind.ASSIGNED,
                    task=task,
                    attempt=token,
                    data={
                        "worker": worker,
                        "snapshot": snapshot,
                        "files": list(files),
                        "devices": list(devices),
                        "deadline": _stamp(moment + deadline),
                    },
                )
            )
            return token

    def release(self, *, token: str, reason: str) -> None:
        """End a live attempt and free its files and devices; refuse one whose Mainboard job may still be running."""
        with self.ledger.exclusive():
            attempt = self.ledger.attempts().get(token)
            if attempt is None or not attempt.live:
                raise Refusal(f"{token} is not a live attempt")
            if attempt.state in UNSAFE:
                raise Refusal(f"{token} may still have a Mainboard job ({attempt.state}); reconcile it before release")
            self.ledger.append(
                Event(
                    at=_stamp(datetime.now(UTC)),
                    kind=Kind.RELEASED,
                    task=attempt.task,
                    attempt=token,
                    data={"reason": reason},
                )
            )

    def status(self) -> list[Attempt]:
        return list(self._live().values())

    def _live(self) -> dict[str, Attempt]:
        return {token: attempt for token, attempt in self.ledger.attempts().items() if attempt.live}

    def _accepted(self) -> set[str]:
        """Tasks with an accepted attempt; their roadmap item stays open until the manager marks it [x]."""
        return {attempt.task for attempt in self.ledger.attempts().values() if attempt.state is Kind.ACCEPTED}

    def _candidates(self) -> list[Item]:
        held = {attempt.task for attempt in self._live().values()} | self._accepted()
        return [item for item in self.roadmap.ready() if item.id not in held]

    @staticmethod
    def _refuse_shared_files(files: tuple[str, ...], live: dict[str, Attempt]) -> None:
        for path in files:
            for attempt in live.values():
                for held in attempt.files:
                    if _related(path, held):
                        raise Refusal(f"{path} overlaps {held} held by {attempt.token}")

    @staticmethod
    def _refuse_shared_devices(devices: tuple[str, ...], live: dict[str, Attempt]) -> None:
        for device in devices:
            for attempt in live.values():
                if any(_same_device(device, held) for held in attempt.devices):
                    raise Refusal(f"device {device} is held by {attempt.token}")


def _coordinator(ledger: Path, roadmap: Path) -> Coordinator:
    return Coordinator(ledger=Ledger(path=ledger), roadmap=Roadmap.load(roadmap))


def _refuse(refusal: Refusal) -> NoReturn:
    LOG.error("%s", refusal)
    raise SystemExit(1) from refusal


def ready_tasks(*, ledger: LedgerOption = LEDGER, roadmap: RoadmapOption = FOLDER) -> None:
    """Print the offered ready tasks in roadmap order, then those with no Files: (never offered)."""
    coordinator = _coordinator(ledger, roadmap)
    for task, files in coordinator.offer():
        sys.stdout.write(f"{task} {' '.join(files)}\n")
    for task in coordinator.unfiled():
        sys.stdout.write(f"{task} needs Files:\n")


def assign_task(
    task: str,
    *,
    worker: Annotated[str, cyclopts.Parameter(help="name of the worker the attempt is given to")],
    files: Annotated[
        tuple[str, ...], cyclopts.Parameter(help="paths the attempt may write; default the roadmap's")
    ] = (),
    devices: Annotated[
        tuple[str, ...], cyclopts.Parameter(name="--device", help="HOST:GPU-UUID, or HOST for a whole host")
    ] = (),
    deadline: Annotated[str, cyclopts.Parameter(help="time budget such as 90m or 2h")] = "2h",
    tree: Annotated[
        Path | None, cyclopts.Parameter(help="snapshot folder made by `snapshot` to pin; default the live tree")
    ] = None,
    ledger: LedgerOption = LEDGER,
    roadmap: RoadmapOption = FOLDER,
) -> None:
    """Record an attempt of TASK and print its token; exit 1 and record nothing when it would duplicate or share."""
    snapshot = Snapshot.load(tree / SNAPSHOT_FILE) if tree is not None else Snapshot.take()
    try:
        token = _coordinator(ledger, roadmap).assign(
            task=task,
            worker=worker,
            snapshot=snapshot.digest,
            files=files,
            devices=devices,
            deadline=_duration(deadline),
        )
    except Refusal as refusal:
        _refuse(refusal)
    sys.stdout.write(f"{token}\n")


def show_status(*, ledger: LedgerOption = LEDGER, roadmap: RoadmapOption = FOLDER) -> None:
    """Print one row per live attempt: token, worker, state, files, devices, deadline and job handle."""
    for attempt in _coordinator(ledger, roadmap).status():
        row = [
            attempt.token,
            attempt.worker,
            attempt.state,
            ",".join(attempt.files) or "-",
            ",".join(attempt.devices) or "-",
            attempt.deadline,
            attempt.handle or "-",
        ]
        sys.stdout.write("\t".join(row) + "\n")


def release_attempt(
    token: str,
    *,
    reason: Annotated[str, cyclopts.Parameter(help="why the attempt ends")],
    ledger: LedgerOption = LEDGER,
    roadmap: RoadmapOption = FOLDER,
) -> None:
    """End a live attempt and free its files and devices; exit 1 when its Mainboard job may still be running."""
    try:
        _coordinator(ledger, roadmap).release(token=token, reason=reason)
    except Refusal as refusal:
        _refuse(refusal)
