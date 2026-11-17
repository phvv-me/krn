"""Briefs for one assigned attempt, and the reuse key that says whether an accepted receipt still answers a question."""

import hashlib
import json
import logging
import math
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, field, fields
from enum import StrEnum, auto
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Annotated

import cyclopts

from krn._internals.dataclass import value

from .coordinator import LEDGER, LedgerOption, RoadmapOption
from .ledger import Attempt, Kind, Ledger
from .provenance import Source, Verdict, check
from .roadmap import FOLDER, Item, Roadmap, paths
from .snapshot import ROOT, SNAPSHOT_FILE, Snapshot, SnapshotError, listed

LOG = logging.getLogger(__name__)
WORKSPACE = ROOT.parents[1]
EVIDENCE = WORKSPACE / "evidence" / "krn" / "coordination" / "krn.py"
LOCK_FILES = (WORKSPACE / "mb.lock", ROOT / "pyproject.toml")
BRIEF = "brief.txt"
MANIFEST = "manifest.json"
NOT_AUTHORIZED = "No commits, publication, paid compute or environment changes are authorized."
TESTS = re.compile(r"(?<![\w/.])(?:krn/krn\.py/)?(tests/[\w/.-]+\.py)")
COMMANDS = re.compile(r"`((?:mb|rg) [^`]+)`")
LINK = re.compile(r"https://[^\s`()<>\[\]]+")
CARD = re.compile(r"[\w.-]+:GPU-[0-9A-Fa-f-]+")
DeviceOption = Annotated[
    tuple[str, ...], cyclopts.Parameter(name="--device", help="HOST:GPU-UUID the receipt ran on; default none")
]
EvidenceOption = Annotated[Path, cyclopts.Parameter(help="evidence folder; tests pass a scratch copy")]


class BriefError(RuntimeError):
    """A brief or reuse lookup the round refuses: the task is not ready, a field is empty, or the tree moved."""


class Study(StrEnum):
    """What a receipt answers: a research reading, a correctness check, or a timed performance measurement."""

    RESEARCH = auto()
    CORRECTNESS = auto()
    PERFORMANCE = auto()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _under(path: str, closure: Sequence[str]) -> bool:
    return any(path == each or path.startswith(each.rstrip("/") + "/") or fnmatchcase(path, each) for each in closure)


def _check_numbers(regression: str, seeds: str) -> None:
    """Refuse a regression that is not a finite number >= 0, or seeds that are not distinct comma-separated integers."""
    try:
        allowed, named = float(regression), [int(each) for each in seeds.split(",")]
    except ValueError as error:
        raise BriefError("--regression must be a number and --seeds comma-separated integers") from error
    if not math.isfinite(allowed) or allowed < 0 or len(set(named)) != len(named):
        raise BriefError("--regression must be finite and >= 0, and --seeds must not repeat")


@value
class Key:
    """What a receipt depends on; a request reuses a receipt only when every field matches.

    `device` is `none` or the one card as `HOST:GPU-UUID`. Clock, isolation and sampling are named for a performance
    key and `n/a` for the others; `packet` is the digest of a research key's packet and `n/a` for the others.
    """

    question: str
    closure: str
    lock: str
    device: str
    policy: str
    kind: Study
    clock: str
    isolation: str
    sampling: str
    packet: str

    def __post_init__(self) -> None:
        unnamed = {each == "n/a" for each in (self.clock, self.isolation, self.sampling)}
        if unnamed != {self.kind is not Study.PERFORMANCE}:
            raise ValueError("clock, isolation and sampling are named for a performance key and n/a otherwise")
        if (self.packet == "n/a") == (self.kind is Study.RESEARCH):
            raise ValueError("packet is named for a research key and n/a otherwise")

    @classmethod
    def from_record(cls, record: dict[str, str]) -> Key:
        return cls(
            question=record["question"],
            closure=record["closure"],
            lock=record["lock"],
            device=record["device"],
            policy=record["policy"],
            kind=Study(record["kind"]),
            clock=record["clock"],
            isolation=record["isolation"],
            sampling=record["sampling"],
            packet=record["packet"],
        )

    def differs(self, other: Key) -> list[str]:
        """The fields on which the two keys disagree, in declaration order."""
        return [each.name for each in fields(self) if getattr(self, each.name) != getattr(other, each.name)]


@value
class Setup:
    """The choices behind a receipt beyond its task, card and closure: numerical policy, study, timing and packet."""

    policy: Annotated[str, cyclopts.Parameter(help="numerical policy the receipt was made under, or none")] = "none"
    kind: Annotated[Study, cyclopts.Parameter(help="what the receipt answers")] = Study.CORRECTNESS
    clock: Annotated[str, cyclopts.Parameter(help="performance: the clock the timings were taken at")] = "unset"
    isolation: Annotated[str, cyclopts.Parameter(help="performance: how the run was kept from other work")] = "unset"
    sampling: Annotated[str, cyclopts.Parameter(help="performance: how many samples were taken and reduced")] = "unset"
    reference: Annotated[str, cyclopts.Parameter(help="research: reference model or matrix family")] = "unset"
    split: Annotated[str, cyclopts.Parameter(help="research: dataset split the metric is read on")] = "unset"
    metric: Annotated[str, cyclopts.Parameter(help="research: quality metric")] = "unset"
    regression: Annotated[str, cyclopts.Parameter(help="research: allowed regression, a number >= 0")] = "unset"
    seeds: Annotated[str, cyclopts.Parameter(help="research: comma-separated distinct integer seeds")] = "unset"
    stop: Annotated[str, cyclopts.Parameter(help="research: stopping rule, fixed before any result")] = "unset"
    compute: Annotated[str, cyclopts.Parameter(help="research: owned runners and the compute they may spend")] = "unset"

    def key(self, *, question: str, closure: str, lock: str, device: str) -> Key:
        timed = self.kind is Study.PERFORMANCE
        packet = self.packet()
        return Key(
            question=question,
            closure=closure,
            lock=lock,
            device=device,
            policy=self.policy,
            kind=self.kind,
            clock=self.clock if timed else "n/a",
            isolation=self.isolation if timed else "n/a",
            sampling=self.sampling if timed else "n/a",
            packet=_sha(json.dumps(packet, sort_keys=True).encode()) if packet else "n/a",
        )

    def packet(self) -> dict[str, str]:
        """The research packet a run names before any result exists; it names every field, or it is refused.

        Empty for a correctness or performance key, so only a research key carries one.
        """
        if self.kind is not Study.RESEARCH:
            return {}
        names = ("reference", "split", "metric", "regression", "seeds", "stop", "compute")
        packet = {name: getattr(self, name) for name in names}
        if missing := [name for name, text in packet.items() if text == "unset"]:
            raise BriefError(f"a research brief names {', '.join('--' + name for name in missing)}")
        _check_numbers(self.regression, self.seeds)
        return packet


@value
class Pin:
    """The source the attempt was given: the HEAD, the snapshot digest, its dirty files and the closure files beyond it.

    `outside` holds the hashes of the writable files outside krn.py, read from disk when the brief was written, since
    the snapshot does not cover them.
    """

    head: str
    digest: str
    dirty: dict[str, str]
    outside: dict[str, str]


@value
class Manifest:
    """The context a worker was given, written as manifest.json beside brief.txt."""

    task: str
    attempt: str
    repository: str = "krn.py"
    snapshot: Pin
    roadmap_digest: str
    dependencies: dict[str, str]
    writable: tuple[str, ...]
    required: tuple[str, ...]
    lock_digest: str
    target: str
    budget: str
    evidence: str
    key: Key
    inputs: dict[str, str]
    licenses: dict[str, Verdict] = field(default_factory=dict)


def _section(item: Item, label: str) -> str:
    if label not in item.sections:
        raise BriefError(f"#{item.id} has no **{label}.** paragraph, so it is not ready")
    return item.sections[label]


def _question(item: Item) -> str:
    return _sha((_section(item, "Do") + "\n" + _section(item, "Check")).encode())


def _tests(item: Item) -> tuple[str, ...]:
    return tuple(dict.fromkeys(TESTS.findall(_section(item, "Check"))))


def _urls(item: Item) -> tuple[str, ...]:
    """The GitHub file URLs the task cites in its Needs paragraph and Refs line; other links are not source files."""
    found = [each.rstrip(".,;:") for each in LINK.findall(_section(item, "Needs") + " " + item.value("Refs"))]
    return tuple(dict.fromkeys(each for each in found if Source.parse(each) is not None))


def _closure(item: Item, writable: Sequence[str]) -> tuple[str, ...]:
    """The paths a receipt depends on: the writable ones, the Needs paths and the test files the Check names."""
    return tuple(sorted({*writable, *paths(_section(item, "Needs")), *_tests(item)}))


def _closure_files(files: dict[str, str], closure: Sequence[str]) -> dict[str, str]:
    """The hash of each file under the closure; an absent path counts as `-`, so creating it changes the digest."""
    names = {path for path in files if _under(path, closure)} | {path for path in closure if path not in files}
    return {path: files.get(path, "-") for path in sorted(names)}


def _closure_digest(files: dict[str, str], closure: Sequence[str]) -> str:
    return _sha("".join(f"{path}\0{digest}\n" for path, digest in _closure_files(files, closure).items()).encode())


def changed_inputs(recorded: dict[str, str], root: Path) -> list[str]:
    """The recorded inputs whose bytes in `root` no longer match, and new files under them, sorted."""
    names = list(recorded)
    now = {**Snapshot.take(root).files, **_outside(root, names)}
    current = _closure_files(now, names)
    return sorted(
        path for path in current.keys() | recorded.keys() if current.get(path, "-") != recorded.get(path, "-")
    )


def _outside(root: Path, closure: Sequence[str]) -> dict[str, str]:
    """Hashes, read from disk now, of the closure files beyond `root`: a file, or the git-listed files of a folder."""
    found: dict[str, str] = {}
    for path in closure:
        target = root / path
        if target.resolve().is_relative_to(root.resolve()):
            continue
        if target.is_file():
            found[path] = _sha(target.read_bytes())
        elif target.is_dir():
            try:
                names = listed(target)
            except subprocess.CalledProcessError as error:
                raise BriefError(f"{path} is a folder outside krn.py that git does not list") from error
            found |= {f"{path}/{name}": _sha((target / name).read_bytes()) for name in names}
    return found


def _device(devices: Sequence[str]) -> str:
    """`none` for no device, else the one card a receipt keys, as `HOST:GPU-UUID`."""
    if not devices:
        return "none"
    if len(devices) == 1 and CARD.fullmatch(devices[0]):
        return devices[0]
    raise BriefError(f"{', '.join(devices)} is not one HOST:GPU-UUID card, and a receipt keys one card or none")


@value
class Receipts:
    """The ledger, roadmap and evidence folder that briefs and reuse lookups read, with the lock files that key them."""

    ledger: Ledger
    roadmap: Roadmap
    evidence: Path = EVIDENCE
    lock_files: tuple[Path, ...] = LOCK_FILES

    def accepted(self, task: str) -> Attempt | None:
        """The last accepted attempt of `task` in ledger order, or None."""
        found = [each for each in self.ledger.attempts().values() if each.task == task and each.state is Kind.ACCEPTED]
        return found[-1] if found else None

    def folder(self, attempt: Attempt) -> Path:
        return self.evidence / attempt.task / attempt.token

    def item(self, task: str) -> Item:
        if (item := self.roadmap.items.get(task)) is None:
            raise BriefError(f"{task} is not a roadmap item")
        return item

    def key(
        self, item: Item, *, closure: Sequence[str], files: dict[str, str], setup: Setup, devices: Sequence[str]
    ) -> Key:
        lock = _sha(b"".join(path.read_bytes() for path in self.lock_files))
        return setup.key(
            question=_question(item),
            closure=_closure_digest(files, closure),
            lock=lock,
            device=_device(devices),
        )


@value
class Briefs(Receipts):
    """Writes the brief and manifest; refuses an unready task, a missing field, a moved tree or a refused file."""

    checker: Callable[[str], Verdict] = check

    def write(
        self, token: str, *, snapshot: Snapshot, setup: Setup, budget: str, target: str, tree: Path | None
    ) -> Path:
        attempt = self._live(token)
        item = self._ready(attempt.task)
        if not attempt.files:
            raise BriefError(f"#{item.id} has no Files: for {token}")
        if snapshot.digest != attempt.snapshot:
            raise BriefError(f"the tree is at {snapshot.digest}, not the {attempt.snapshot} that {token} was assigned")
        if setup.kind is Study.PERFORMANCE and "unset" in (setup.clock, setup.isolation, setup.sampling):
            raise BriefError("a performance brief names --clock, --isolation and --sampling")
        folder = self.folder(attempt)
        if (folder / BRIEF).exists():
            raise BriefError(f"{folder} already holds a brief; attempts are never overwritten")
        closure = _closure(item, attempt.files)
        outside = _outside(snapshot.root, closure)
        files = {**snapshot.files, **outside}
        key = self.key(item, closure=closure, files=files, setup=setup, devices=attempt.devices)
        licenses = self._licenses(item)
        manifest = Manifest(
            task=item.id,
            attempt=token,
            snapshot=Pin(
                head=snapshot.head,
                digest=snapshot.digest,
                dirty={p: snapshot.files[p] for p in snapshot.dirty},
                outside=outside,
            ),
            roadmap_digest=self._roadmap_digest(),
            dependencies=self._dependencies(item),
            writable=attempt.files,
            required=tuple(_tests(item)),
            lock_digest=key.lock,
            target=target,
            budget=budget,
            evidence=str(folder),
            key=key,
            inputs=_closure_files(files, closure),
            licenses=licenses,
        )
        folder.mkdir(parents=True, exist_ok=True)
        text = self._text(item, attempt, snapshot, folder, budget, tree, setup.packet())
        (folder / BRIEF).write_text(text, encoding="utf-8")
        (folder / MANIFEST).write_text(json.dumps(asdict(manifest), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return folder

    def _live(self, token: str) -> Attempt:
        attempt = self.ledger.attempts().get(token)
        if attempt is None or not attempt.live:
            raise BriefError(f"{token} is not a live attempt")
        return attempt

    def _ready(self, task: str) -> Item:
        item = self.item(task)
        if task not in {each.id for each in self.roadmap.ready()}:
            raise BriefError(f"{task} is not ready to hand out")
        return item

    def _licenses(self, item: Item) -> dict[str, Verdict]:
        """The verdict of each source file the task cites; one refused file refuses the whole brief."""
        verdicts = {url: self.checker(url) for url in _urls(item)}
        if refused := [each for each in verdicts.values() if not each.admitted]:
            raise BriefError("; ".join(f"{each.url} is not admitted: {each.reason}" for each in refused))
        return verdicts

    def _dependencies(self, item: Item) -> dict[str, str]:
        """Each `Depends:` id of the item or its ancestors, with the folder of its last accepted attempt."""
        found = {}
        for dep in dict.fromkeys(dep for each in self.roadmap.lineage(item) for dep in each.depends):
            receipt = self.accepted(dep)
            if receipt is None:
                raise BriefError(f"dependency #{dep} has no accepted attempt")
            found[dep] = str(self.folder(receipt))
        return found

    def _roadmap_digest(self) -> str:
        return _sha(
            b"".join(
                path.relative_to(self.roadmap.folder).as_posix().encode() + b"\0" + path.read_bytes()
                for path in sorted(self.roadmap.folder.rglob("*.md"))
            )
        )

    def _text(
        self,
        item: Item,
        attempt: Attempt,
        snapshot: Snapshot,
        folder: Path,
        budget: str,
        tree: Path | None,
        packet: dict[str, str],
    ) -> str:
        ancestors = [each.id for each in list(self.roadmap.lineage(item))[1:]]
        needs = paths(_section(item, "Needs"))
        header = [
            f"Implement krn.py/{item.id} on {snapshot.digest}, preserving "
            f"{' '.join('#' + each for each in ancestors) or 'no parent contract'}.",
            f"Change only {', '.join(attempt.files)}; read {', '.join(needs) or 'the task text'}.",
            "Repository: krn.py",
            f"Task: {item.id}",
            f"Attempt: {attempt.token}",
            f"Worker: {attempt.worker}",
            f"Snapshot digest: {snapshot.digest}",
            f"Writable paths: {', '.join(attempt.files)}",
            f"Source locations: {', '.join(needs) or 'none'}",
            "Check commands:",
            *[f"  {command}" for command in COMMANDS.findall(_section(item, "Check"))],
        ]
        if tree is not None:
            work = tree.resolve() / "work"
            header.append(f"Isolated tree: {work}; run the tests there with -c {work}/pyproject.toml --rootdir {work}.")
        if packet:
            header.append("Research packet: " + ", ".join(f"{name}={text}" for name, text in packet.items()))
        header += [f"Time budget: {budget}", f"Evidence destination: {folder}", NOT_AUTHORIZED]
        body = [_section(item, label) for label in ("Do", "Needs", "Deliver", "Check")]
        return (
            "\n".join(header) + "\n\n" + "\n\n".join(body) + f"\n\nRoadmap context:\n\n{self.roadmap.context(item)}\n"
        )


@value
class Reuse(Receipts):
    """Finds the accepted attempt whose key equals the question asked now, or the nearest and the fields that differ."""

    def nearest(
        self, task: str, *, snapshot: Snapshot, setup: Setup, devices: Sequence[str] = ()
    ) -> tuple[Attempt | None, list[str]]:
        item = self.item(task)
        closure = _closure(item, self.roadmap.files(item))
        files = {**snapshot.files, **_outside(snapshot.root, closure)}
        request = self.key(item, closure=closure, files=files, setup=setup, devices=devices)
        best: tuple[Attempt, list[str]] | None = None
        for attempt in self.ledger.attempts().values():
            if attempt.task == task and attempt.state is Kind.ACCEPTED:
                differing = self._stored(attempt).differs(request)
                if best is None or len(differing) <= len(best[1]):
                    best = (attempt, differing)
        return best if best is not None else (None, ["no accepted attempt"])

    def _stored(self, attempt: Attempt) -> Key:
        manifest = self.folder(attempt) / MANIFEST
        if not manifest.is_file():
            raise BriefError(f"{manifest} is missing; materialize the attempt from the lake first")
        return Key.from_record(json.loads(manifest.read_text(encoding="utf-8"))["key"])


SetupOptions = Annotated[Setup, cyclopts.Parameter(name="*")]
DEFAULT_SETUP = Setup()


def _snapshot(tree: Path | None) -> Snapshot:
    return Snapshot.load(tree / SNAPSHOT_FILE) if tree is not None else Snapshot.take()


def write_brief(
    attempt: Annotated[str, cyclopts.Parameter(help="token of a live attempt, as assign prints it")],
    *,
    setup: SetupOptions = DEFAULT_SETUP,
    tree: Annotated[
        Path | None, cyclopts.Parameter(help="snapshot folder made by `snapshot`; default the live tree")
    ] = None,
    budget: Annotated[str, cyclopts.Parameter(help="time budget written into the brief")] = "2h",
    target: Annotated[str, cyclopts.Parameter(help="target the attempt runs on")] = "cpu",
    ledger: LedgerOption = LEDGER,
    roadmap: RoadmapOption = FOLDER,
    evidence: EvidenceOption = EVIDENCE,
) -> None:
    """Write the brief and manifest of ATTEMPT into its evidence folder and print the folder; exit 2 on a refusal."""
    briefs = Briefs(ledger=Ledger(path=ledger), roadmap=Roadmap.load(roadmap), evidence=evidence)
    try:
        folder = briefs.write(attempt, snapshot=_snapshot(tree), setup=setup, budget=budget, target=target, tree=tree)
    except (BriefError, SnapshotError) as refusal:
        LOG.error("%s", refusal)
        raise SystemExit(2) from refusal
    sys.stdout.write(f"{folder}\n")


def reuse_lookup(
    task: str,
    *,
    devices: DeviceOption = (),
    setup: SetupOptions = DEFAULT_SETUP,
    ledger: LedgerOption = LEDGER,
    roadmap: RoadmapOption = FOLDER,
    evidence: EvidenceOption = EVIDENCE,
) -> None:
    """Print `reuse ATTEMPT` when a receipt answers the question, else `rerun:` and the fields that differ (exit 1)."""
    reuse = Reuse(ledger=Ledger(path=ledger), roadmap=Roadmap.load(roadmap), evidence=evidence)
    try:
        attempt, differing = reuse.nearest(task, snapshot=Snapshot.take(), setup=setup, devices=devices)
    except (BriefError, SnapshotError) as refusal:
        LOG.error("%s", refusal)
        raise SystemExit(2) from refusal
    if attempt is not None and not differing:
        sys.stdout.write(f"reuse {attempt.token}\n")
        return
    sys.stdout.write(f"rerun: {', '.join(differing)}\n")
    raise SystemExit(1)
