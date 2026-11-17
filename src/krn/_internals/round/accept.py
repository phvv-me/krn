"""Acceptance of an attempt by its evidence: named cases pass and fetched artifacts hash; then lake retention."""

import hashlib
import json
import logging
import re
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated
from xml.etree import ElementTree

import cyclopts

from krn._internals.dataclass import value

from .brief import EVIDENCE, MANIFEST, BriefError, EvidenceOption, Receipts, changed_inputs
from .coordinator import LEDGER, UNSAFE, LedgerOption, Refusal, RoadmapOption
from .ledger import Attempt, Event, Kind, Ledger
from .roadmap import FOLDER, Roadmap
from .snapshot import ROOT

LOG = logging.getLogger(__name__)
PORTABLE = Path("/Volumes/PORTABLE")
SUMS = "SHA256SUMS"
PREFIX = "krn/krn.py/"
TIMEOUT_SECONDS = 3600
FETCH = re.compile(r"--fetch\b|\bfetched (?:output|artifacts?)\b")
SUM_LINE = re.compile(r"([0-9a-f]{64})  (.+)")


class Rejected(RuntimeError):
    """Evidence that does not meet an attempt's named cases or fetched artifacts; the message is the first reason."""


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _event(attempt: Attempt, kind: Kind, data: dict[str, str | list[str]]) -> Event:
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    return Event(at=stamp, kind=kind, task=attempt.task, attempt=attempt.token, data=data)


def _defect(case: ElementTree.Element) -> str | None:
    """Why a case did not pass, or None when it passed; junit names the file only through its classname."""
    tags = {child.tag for child in case}
    if tags & {"failure", "error"}:
        return "failed"
    return "was skipped" if "skipped" in tags else None


def _cases_named(cases: Sequence[ElementTree.Element], requirement: str) -> list[ElementTree.Element]:
    """The junit cases of a required test file, or of one node id with its parametrized variants."""
    path, _, node = requirement.removeprefix(PREFIX).partition("::")
    dotted = path.removesuffix(".py").replace("/", ".")
    found = [
        case
        for case in cases
        if (classname := case.get("classname", "")) == dotted or classname.startswith(f"{dotted}.")
    ]
    if name := node.rpartition("::")[2]:
        found = [case for case in found if (each := case.get("name", "")) == name or each.startswith(f"{name}[")]
    return found


def _require(requirement: str, cases: Sequence[ElementTree.Element]) -> None:
    """Every case of the requirement must exist and pass: a skipped case fails the requirement too."""
    named = _cases_named(cases, requirement)
    if not named:
        raise Rejected(f"required case {requirement} is missing from the junit file")
    for case in named:
        if defect := _defect(case):
            raise Rejected(f"required case {case.get('classname', '')}::{case.get('name', '')} {defect}")


def _verified(fetched: Path) -> list[str]:
    """Every file under `fetched` must be listed in its SHA256SUMS with the digest it has now; returns their names."""
    sums_file = fetched / SUMS
    if not sums_file.is_file():
        raise Rejected(f"{fetched} has no {SUMS}")
    listed = {}
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        if match := SUM_LINE.fullmatch(line):
            listed[match[2]] = match[1]
    names = sorted(
        path.relative_to(fetched).as_posix() for path in fetched.rglob("*") if path.is_file() and path != sums_file
    )
    for name in names:
        if name not in listed:
            raise Rejected(f"{name} is not listed in {SUMS}")
        if _digest(fetched / name) != listed[name]:
            raise Rejected(f"{name}: sha256 differs")
    for name in listed:
        if not (fetched / name).is_file():
            raise Rejected(f"{name} is listed in {SUMS} but missing")
    return names


@value
class Acceptance(Receipts):
    """Accepts an attempt whose inputs still match its brief and whose named cases and fetched artifacts pass.

    Changed inputs refuse without recording, so the attempt stays live; failed evidence is recorded as rejected.
    """

    root: Path = ROOT

    def accept(self, token: str, *, junit: Path, require: Sequence[str], fetched: Path | None) -> tuple[Kind, str]:
        with self.ledger.exclusive():
            attempt = self._open(token)
            if changed := changed_inputs(self._inputs(attempt), self.root):
                raise Refusal(f"{token} cannot be accepted: {', '.join(changed)} changed since its brief")
            required = (*self._required(attempt), *require)
            try:
                verified = self._verify(attempt, junit=junit, required=required, fetched=fetched)
            except Rejected as rejection:
                self.ledger.append(_event(attempt, Kind.REJECTED, {"reason": str(rejection)}))
                return Kind.REJECTED, str(rejection)
            self.ledger.append(_event(attempt, Kind.ACCEPTED, {"junit": _digest(junit), "verified": verified}))
            return Kind.ACCEPTED, ""

    def _inputs(self, attempt: Attempt) -> dict[str, str]:
        return json.loads(self._manifest(attempt).read_text(encoding="utf-8"))["inputs"]

    def _manifest(self, attempt: Attempt) -> Path:
        manifest = self.folder(attempt) / MANIFEST
        if not manifest.is_file():
            raise BriefError(f"{attempt.token} has no brief, so its cases and inputs are unknown")
        return manifest

    def _open(self, token: str) -> Attempt:
        attempt = self.ledger.attempts().get(token)
        if attempt is None or not attempt.live:
            raise Refusal(f"{token} is not a live attempt")
        if attempt.state in UNSAFE - {Kind.SUBMITTED}:
            raise Refusal(f"attempt is {attempt.state}; run reconcile")
        return attempt

    def _required(self, attempt: Attempt) -> tuple[str, ...]:
        return tuple(json.loads(self._manifest(attempt).read_text(encoding="utf-8"))["required"])

    def _verify(self, attempt: Attempt, *, junit: Path, required: Sequence[str], fetched: Path | None) -> list[str]:
        try:
            cases = list(ElementTree.parse(junit).getroot().iter("testcase"))
        except ElementTree.ParseError as error:
            raise Rejected(f"junit file does not parse: {error}") from error
        for requirement in dict.fromkeys(required):
            _require(requirement, cases)
        verified = _verified(fetched) if fetched is not None else []
        if FETCH.search(self.item(attempt.task).sections.get("Deliver", "")) and not verified:
            raise Rejected("Deliver names fetched output, and none was fetched")
        if not required and not verified:
            raise Rejected("no case is named and nothing was fetched, so there is no evidence to accept")
        return verified


@value
class Retention(Receipts):
    """Ingests an attempt's folder and checks it; evicts it only once accepted and checked; records the replica."""

    mb: str = "mb"
    portable: Path = PORTABLE

    def retain(self, token: str) -> tuple[bool, bool]:
        """Returns whether the lake check passed and whether the folder was evicted."""
        attempt = self.ledger.attempts().get(token)
        if attempt is None:
            raise Refusal(f"{token} is not an attempt of this ledger")
        folder = self.folder(attempt)
        if not self._lake("ingest", folder):
            raise Refusal(f"mb data lake ingest {folder} failed; nothing was recorded")
        checked = self._lake("check")
        replica = self.portable.is_mount() and self._lake("replicate", self.portable / "lake-replica")
        evicted = attempt.state is Kind.ACCEPTED and checked and self._lake("evict", folder)
        with self.ledger.exclusive():
            self.ledger.append(
                _event(
                    attempt,
                    Kind.RETAINED,
                    {
                        "replica": "present" if replica else "absent",
                        "check": "passed" if checked else "failed",
                        "evicted": "yes" if evicted else "no",
                    },
                )
            )
        return checked, evicted

    def _lake(self, verb: str, *paths: Path | str) -> bool:
        """Run `mb data lake VERB PATHS`; True when it exits 0 within the time limit."""
        command = [self.mb, "data", "lake", verb, *map(str, paths)]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT_SECONDS, check=False)
        except OSError, subprocess.TimeoutExpired:
            return False
        if completed.returncode:
            LOG.warning("%s exited %s: %s", " ".join(command), completed.returncode, completed.stderr.strip())
        return completed.returncode == 0


def accept_attempt(
    attempt: Annotated[str, cyclopts.Parameter(help="token of an attempt that has a brief")],
    *,
    junit: Annotated[Path, cyclopts.Parameter(help="pytest junit XML the checks wrote")],
    require: Annotated[
        tuple[str, ...], cyclopts.Parameter(help="extra test file or node id that must pass, beside the brief's")
    ] = (),
    fetched: Annotated[
        Path | None, cyclopts.Parameter(help="folder of fetched artifacts with a SHA256SUMS file")
    ] = None,
    root: Annotated[
        Path, cyclopts.Parameter(help="git repository the brief's inputs are read from; trials pass a throwaway one")
    ] = ROOT,
    ledger: LedgerOption = LEDGER,
    roadmap: RoadmapOption = FOLDER,
    evidence: EvidenceOption = EVIDENCE,
) -> None:
    """Accept ATTEMPT when its inputs and named cases pass; exit 1 with the reason on a refusal or a rejection."""
    acceptance = Acceptance(ledger=Ledger(path=ledger), roadmap=Roadmap.load(roadmap), evidence=evidence, root=root)
    try:
        kind, reason = acceptance.accept(attempt, junit=junit, require=require, fetched=fetched)
    except (BriefError, Refusal, OSError) as refusal:
        LOG.error("%s", refusal)
        raise SystemExit(1) from refusal
    if kind is Kind.REJECTED:
        sys.stdout.write(f"rejected: {reason}\n")
        raise SystemExit(1)
    sys.stdout.write(f"accepted {attempt}\n")


def retain_attempt(
    attempt: Annotated[str, cyclopts.Parameter(help="token of an attempt, as assign prints it")],
    *,
    mb: Annotated[str, cyclopts.Parameter(help="the mb command; trials pass a fake")] = "mb",
    ledger: LedgerOption = LEDGER,
    roadmap: RoadmapOption = FOLDER,
    evidence: EvidenceOption = EVIDENCE,
) -> None:
    """Ingest ATTEMPT into the lake and check it; evict it only once accepted, and say whether the replica exists."""
    retention = Retention(ledger=Ledger(path=ledger), roadmap=Roadmap.load(roadmap), evidence=evidence, mb=mb)
    try:
        checked, evicted = retention.retain(attempt)
    except (BriefError, Refusal) as refusal:
        LOG.error("%s", refusal)
        raise SystemExit(1) from refusal
    sys.stdout.write(f"check: {'passed' if checked else 'failed'} evicted: {'yes' if evicted else 'no'}\n")
    if not checked:
        raise SystemExit(1)
