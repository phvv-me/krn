"""Submissions to Mainboard that survive a lost reply: intent first, the job named by its token, reconciled after."""

import json
import logging
import re
import shlex
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum, auto
from typing import Annotated

import cyclopts

from krn._internals.dataclass import value

from .coordinator import LEDGER, UNSAFE, LedgerOption, Refusal
from .ledger import Attempt, Event, Kind, Ledger

LOG = logging.getLogger(__name__)
TIMEOUT_SECONDS = 120
LIST_LIMIT = 500
TERMINAL = frozenset({"ok", "failed", "timeout", "vanished", "done", "cancelled", "canceled", "settled"})
HANDLE = re.compile(r"""\bhandle["']?\s*[=:]\s*["']?([\w.-]+)""")
HOST = re.compile(r"""\bhost["']?\s*[=:]\s*["']?([\w.-]+)""")


class Blocker(StrEnum):
    """Why an attempt cannot proceed, as the blocker report of CONTRIBUTING.md names it."""

    DEPENDENCY = auto()
    DECISION = auto()
    CONTRACT = auto()
    IMPLEMENTATION = auto()
    ENVIRONMENT = auto()


def _stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _handle(output: str) -> tuple[str, str] | None:
    """The handle and host that `mb job submit` printed, or None when it printed no handle."""
    if (handle := HANDLE.search(output)) is None:
        return None
    host = HOST.search(output)
    return handle[1], host[1] if host else ""


def _rows(output: str) -> list[dict[str, str]]:
    """The job rows `mb job list --json` printed; no output is no jobs."""
    if not output.strip():
        return []
    parsed = json.loads(output)
    return parsed["jobs"] if isinstance(parsed, dict) else parsed


@value
class Submissions:
    """Submits, reconciles and resolves the attempts of one ledger through the `mb` command."""

    ledger: Ledger
    mb: str = "mb"

    def submit(self, token: str, arguments: Sequence[str], *, wait: bool) -> tuple[Kind, str]:
        """Record the intent, call `mb job submit --name TOKEN`, then record the handle, or uncertain on any doubt."""
        command = [self.mb, "job", "submit", "--name", token, *arguments, *(["--wait"] if wait else [])]
        with self.ledger.exclusive():
            attempt = self._live(token)
            if attempt.state is Kind.SUBMITTED:
                raise Refusal(f"{token} already runs as job {attempt.handle}; it is never resubmitted")
            if attempt.state in UNSAFE:
                raise Refusal(f"attempt is {attempt.state}; run reconcile")
            self._record(attempt, Kind.INTENT, {"command": shlex.join(command)})
        output = self._run(command)
        found = _handle(output) if output is not None else None
        with self.ledger.exclusive():
            if found is None:
                self._record(attempt, Kind.UNCERTAIN, {"reason": "no reply with a handle; a job may have started"})
                return Kind.UNCERTAIN, ""
            self._record(attempt, Kind.SUBMITTED, {"handle": found[0], "host": found[1]})
            return Kind.SUBMITTED, found[0]

    def reconcile(self) -> list[str]:
        """Adopt the job named by each intent or uncertain attempt; return what stays unresolved, for the manager."""
        rows = self._jobs()
        problems = []
        with self.ledger.exclusive():
            for attempt in self.ledger.attempts().values():
                if not attempt.live or attempt.state not in {Kind.INTENT, Kind.UNCERTAIN}:
                    continue
                named = [row for row in rows if row.get("name") == attempt.token]
                if len(named) == 1:
                    row = named[0]
                    self._record(
                        attempt, Kind.SUBMITTED, {"handle": str(row["handle"]), "host": str(row.get("host", ""))}
                    )
                elif named:
                    problems.append(f"conflict: {len(named)} jobs are named {attempt.token}; the manager resolves it")
                else:
                    if attempt.state is Kind.INTENT:
                        self._record(attempt, Kind.UNCERTAIN, {"reason": "reconcile found no job"})
                    problems.append(f"{attempt.token} stays uncertain; on the target run: mb proc list {attempt.token}")
        return problems

    def resolve(self, token: str, *, started: str, not_started: bool, evidence: str) -> None:
        """The manager's decision on an uncertain attempt: its job started under HANDLE, or it did not start."""
        if bool(started) == not_started:
            raise Refusal("resolve takes --started HANDLE or --not-started --evidence TEXT")
        if not_started and not evidence:
            raise Refusal("--not-started needs --evidence TEXT")
        with self.ledger.exclusive():
            attempt = self._live(token)
            if attempt.state not in UNSAFE:
                raise Refusal(f"{token} is {attempt.state}; only an uncertain attempt is resolved")
            if started:
                self._record(attempt, Kind.SUBMITTED, {"handle": started, "evidence": evidence})
            else:
                self._record(attempt, Kind.RELEASED, {"reason": f"not started: {evidence}"})

    def block(self, token: str, *, blocker: Blocker, next_step: str) -> None:
        """End an attempt as blocked, freeing its reservations once no job of it is live."""
        with self.ledger.exclusive():
            attempt = self._live(token)
            if attempt.state is Kind.SUBMITTED:
                if not self._settled(attempt):
                    raise Refusal(f"{token} has a live job {attempt.handle}; block it after the job settles")
            elif attempt.state in UNSAFE:
                raise Refusal(f"{token} is {attempt.state}; reconcile or resolve it before blocking")
            self._record(attempt, Kind.RELEASED, {"reason": "blocked", "class": blocker, "next": next_step})

    def _live(self, token: str) -> Attempt:
        attempt = self.ledger.attempts().get(token)
        if attempt is None or not attempt.live:
            raise Refusal(f"{token} is not a live attempt")
        return attempt

    def _record(self, attempt: Attempt, kind: Kind, data: dict[str, str | list[str]]) -> None:
        self.ledger.append(Event(at=_stamp(), kind=kind, task=attempt.task, attempt=attempt.token, data=data))

    def _settled(self, attempt: Attempt) -> bool:
        rows = [row for row in self._jobs() if row.get("handle") == attempt.handle]
        return bool(rows) and all(row.get("state") in TERMINAL for row in rows)

    def _jobs(self) -> list[dict[str, str]]:
        output = self._run([self.mb, "job", "list", "--json", "--limit", str(LIST_LIMIT)])
        if output is None:
            raise Refusal("mb job list did not answer; run reconcile again")
        return _rows(output)

    def _run(self, command: Sequence[str]) -> str | None:
        """Standard output of `command` when it exits 0 within the time limit, else None."""
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            return None
        return completed.stdout if completed.returncode == 0 else None


def submit_job(
    attempt: Annotated[str, cyclopts.Parameter(help="token of an assigned attempt, as assign prints it")],
    *arguments: Annotated[str, cyclopts.Parameter(help="arguments of mb job submit, after --")],
    wait: Annotated[bool, cyclopts.Parameter(help="forward --wait so the call returns at settlement")] = False,
    mb: Annotated[str, cyclopts.Parameter(help="the mb command; trials pass a fake")] = "mb",
    ledger: LedgerOption = LEDGER,
) -> None:
    """Submit ARGUMENTS as the job of ATTEMPT; print its handle, or `uncertain` (exit 1) when no handle came back."""
    submissions = Submissions(ledger=Ledger(path=ledger), mb=mb)
    try:
        kind, handle = submissions.submit(attempt, arguments, wait=wait)
    except Refusal as refusal:
        LOG.error("%s", refusal)
        raise SystemExit(1) from refusal
    if kind is Kind.UNCERTAIN:
        sys.stdout.write("uncertain\n")
        raise SystemExit(1)
    sys.stdout.write(f"submitted {handle}\n")


def reconcile_jobs(
    *,
    mb: Annotated[str, cyclopts.Parameter(help="the mb command; trials pass a fake")] = "mb",
    ledger: LedgerOption = LEDGER,
) -> None:
    """Adopt the jobs the registry names for intent and uncertain attempts; exit 1 and list what stays unresolved."""
    try:
        problems = Submissions(ledger=Ledger(path=ledger), mb=mb).reconcile()
    except Refusal as refusal:
        LOG.error("%s", refusal)
        raise SystemExit(1) from refusal
    for problem in problems:
        sys.stdout.write(f"{problem}\n")
    if problems:
        raise SystemExit(1)


def resolve_attempt(
    attempt: Annotated[str, cyclopts.Parameter(help="token of an uncertain attempt")],
    *,
    started: Annotated[str, cyclopts.Parameter(help="the job started; its handle")] = "",
    not_started: Annotated[bool, cyclopts.Parameter(help="the job did not start")] = False,
    evidence: Annotated[str, cyclopts.Parameter(help="what shows the decision, required with --not-started")] = "",
    ledger: LedgerOption = LEDGER,
) -> None:
    """Record the manager's decision on an uncertain ATTEMPT: its handle, or that it did not start."""
    try:
        Submissions(ledger=Ledger(path=ledger)).resolve(
            attempt, started=started, not_started=not_started, evidence=evidence
        )
    except Refusal as refusal:
        LOG.error("%s", refusal)
        raise SystemExit(1) from refusal


def block_attempt(
    attempt: Annotated[str, cyclopts.Parameter(help="token of a live attempt")],
    *,
    blocker: Annotated[Blocker, cyclopts.Parameter(name="--class", help="why it cannot proceed")],
    next_step: Annotated[str, cyclopts.Parameter(name="--next", help="what unblocks it")],
    mb: Annotated[str, cyclopts.Parameter(help="the mb command; trials pass a fake")] = "mb",
    ledger: LedgerOption = LEDGER,
) -> None:
    """End ATTEMPT as blocked and free its reservations; exit 1 while a job of it may still run."""
    try:
        Submissions(ledger=Ledger(path=ledger), mb=mb).block(attempt, blocker=blocker, next_step=next_step)
    except Refusal as refusal:
        LOG.error("%s", refusal)
        raise SystemExit(1) from refusal
