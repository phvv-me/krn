"""`kbench campaign`: run a campaign, the unit a comparison is repeated in, here or on every named mb host.

A sitting is one fresh process that times one language of one environment on one example. The campaign first runs
every sitting once unrecorded, with the protocol's compile bound lifted to `prime_compile_seconds`, which fills the
compile caches and the autotuners once; every recorded sitting then holds each version to the protocol's own bounds (a
compile of 10 s and a timed run of 3 s). Then it runs `replicates` rounds; each round runs every sitting once, in an
order drawn from the plan's seed and the round, so no language always follows a hot device or always meets a cold one,
and every row carries its session (`kbench.records.Session`). The statistics pool processes, the unit the variance
between runs lives in. A sitting past its timeout gets SIGINT, so pytest still writes the rows it has, and SIGKILL a
grace later; a campaign never runs twice into one `out`.

The environments, their commands and each host's device labels and card come from the project's `kbench.toml`
(`kbench.project`), for the machine the campaign runs on, so one plan serves every host. A plan reads:

    name = "four"
    seed = 1
    replicates = 3
    examples = ["L1_023", "L1_026"]         # example folders, or the one folder each begins
    languages = ["krn", "torch", "triton"]  # optional: the languages of the project's environments to time
    twins = ["torch"]                        # optional: timed again under their own command as `twin`, the A/A check
    arguments = ["--bench-grid"]
    timeout = 1800                           # seconds a recorded sitting may run
    test_timeout = 120                       # seconds an item's setup or teardown may run: its inputs and reference
    prime_timeout = 14400                    # seconds an unrecorded first sitting may run, its compiles included
    prime_compile_seconds = 1800             # an item's compile bound in that first round, autotuners included
    variables = { XLA_PYTHON_CLIENT_PREALLOCATE = "false" }   # set in every sitting

Its rows, logs and ledger go to `<project runs>/../campaigns/<name>`, or the plan's `out`:

    mb run kbench campaign run four.toml                         # this machine
    mb run kbench campaign submit four.toml --on crimson,silo    # one mb job a host, rows fetched home
"""

import json
import logging
import os
import platform
import signal
import subprocess
import time
import tomllib
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import cyclopts
import numpy as np

from ._values import value
from .project import Environment, Project
from .records import Session

APP = cyclopts.App(name="campaign", help=__doc__.splitlines()[0])
log = logging.getLogger("kbench.campaign")
PROJECT = Path("krn/krn.py")  # the workspace's one kbench project, relative to the workspace root
TWIN = "twin"  # the session environment of the A/A twins
SITTING_SECONDS = 1800.0  # the default time a recorded sitting may run
TEST_SECONDS = 120.0  # the default time an item's setup or teardown may run
PRIME_SECONDS = 14400.0  # the default time an unrecorded first sitting may run, its compiles included
PRIME_COMPILE_SECONDS = 1800.0  # the default compile bound of an item in that first round
GRACE_SECONDS = 120.0  # the time an interrupted sitting has to write its rows before it is killed
JOB_WALLTIME = "24:00:00"  # a host's job, the priming round included; the hosts' default of 30 minutes is too short


@value
class Seat:
    """Languages one environment times in a campaign, under the session environment `label`."""

    label: str
    environment: Environment
    languages: tuple[str, ...]


@value
class Sitting:
    """One process of a campaign: a language of a seat, on one example."""

    seat: Seat
    language: str
    example: Path

    def label(self) -> str:
        """`environment/language/example`, the sitting's name in the ledger."""
        return f"{self.seat.label}/{self.language}/{self.example.name}"


@value
class Plan:
    """A campaign's plan, read from its TOML file for the machine it runs on; see the module's docstring."""

    name: str
    seed: int
    replicates: int
    project: Project
    out: Path
    examples: tuple[Path, ...]
    seats: tuple[Seat, ...]
    arguments: tuple[str, ...] = ()
    timeout: float = SITTING_SECONDS
    test_timeout: float = TEST_SECONDS
    prime_timeout: float = PRIME_SECONDS
    prime_compile_seconds: float = PRIME_COMPILE_SECONDS
    variables: tuple[tuple[str, str], ...] = ()

    @property
    def campaign(self) -> str:
        """The campaign's name in every row, `name@seed`, which a different seed changes."""
        return f"{self.name}@{self.seed}"

    @classmethod
    def load(cls, path: Path, *, system: str) -> Plan:
        """The plan in the TOML file at `path`, its seats the project's environments that serve `system`."""
        table = tomllib.loads(path.read_text())
        if (replicates := table["replicates"]) < 2:
            raise ValueError("a campaign needs at least two replicates, or no variance between processes is seen")
        project = Project.load(PROJECT)
        chosen = set(table.get("languages", ()))
        seats = [
            Seat(label=env.name, environment=env, languages=kept)
            for env in project.environments
            if env.system in (None, system)
            and (kept := tuple(name for name in env.languages if not chosen or name in chosen))
        ]
        seats += [
            Seat(label=TWIN, environment=project.environment(twin, system=system), languages=(twin,))
            for twin in table.get("twins", ())
        ]
        return cls(
            name=table["name"],
            seed=table["seed"],
            replicates=replicates,
            project=project,
            out=Path(table.get("out", project.runs.parent / "campaigns" / table["name"])),
            examples=tuple(folder for name in table["examples"] for folder in project.select(name)),
            seats=tuple(seats),
            arguments=tuple(table.get("arguments", ())),
            timeout=float(table.get("timeout", SITTING_SECONDS)),
            test_timeout=float(table.get("test_timeout", TEST_SECONDS)),
            prime_timeout=float(table.get("prime_timeout", PRIME_SECONDS)),
            prime_compile_seconds=float(table.get("prime_compile_seconds", PRIME_COMPILE_SECONDS)),
            variables=tuple(sorted((key, str(setting)) for key, setting in table.get("variables", {}).items())),
        )

    def order(self, replicate: int) -> list[Sitting]:
        """The sittings of `replicate` in the order its seed draws, the same on every rerun of the plan."""
        sittings = self.sittings()
        return [sittings[index] for index in np.random.default_rng([self.seed, replicate]).permutation(len(sittings))]

    def sittings(self) -> list[Sitting]:
        """Every sitting of the plan, in the plan's own order."""
        return [
            Sitting(seat=seat, language=language, example=example)
            for seat in self.seats
            for language in seat.languages
            for example in self.examples
        ]


class Campaign:
    """The run of one plan: the unrecorded priming round, then the replicates, each sitting a fresh process.

    A ledger line per sitting, `<campaign>.jsonl` in the plan's `out`, says when it ran, in which round and order, how
    it ended, how long it took and how many rows it wrote, and its output goes to a log of its own."""

    def __init__(self, plan: Plan) -> None:
        self._plan = plan
        host = platform.node().split(".")[0]  # every host of a campaign brings its rows home into one folder
        self._logs = plan.out / "logs" / host
        self._ledger = plan.out / f"{plan.campaign}-{host}.jsonl"

    def _command(self, sitting: Sitting, session: Session | None) -> list[str]:
        """The command line of a sitting, pytest in the project inside its environment.

        A priming sitting writes no rows and lifts the compile bound."""
        plan = self._plan
        arguments = [str(sitting.example), f"--bench-languages={sitting.language}", *plan.arguments]
        arguments += ["-q", "-p", "no:cacheprovider", "--tb=line", "--timeout", f"{plan.test_timeout:g}"]
        if session is None:
            arguments += ["--bench-compile-seconds", f"{plan.prime_compile_seconds:g}"]
        else:
            arguments += ["--bench-json", f"{Path.cwd() / plan.out}/", "--bench-session", str(session)]
        return ["sh", "-c", sitting.seat.environment.script(plan.project, arguments, dict(plan.variables))]

    def _rows(self, files: set[Path]) -> int:
        """The rows of the files in `out` that are not among `files`, the ones a sitting just wrote."""
        return sum(len(json.loads(path.read_text())) for path in set(self._plan.out.glob("*.json")) - files)

    def _sit(self, sitting: Sitting, session: Session | None) -> None:
        """Run one sitting to its end or its timeout, then write its ledger line.

        A runner that stops on an error or an interrupt kills the sitting's process group first, so no orphan keeps
        the device."""
        name = "prime" if session is None else f"r{session.replicate}-{session.order:03d}"
        log_path = self._logs / f"{self._plan.campaign}-{name}-{sitting.label().replace('/', '-')}.log"
        began, started = time.monotonic(), datetime.now(UTC).isoformat(timespec="seconds")
        files = set(self._plan.out.glob("*.json"))
        with log_path.open("w") as output:
            process = subprocess.Popen(
                self._command(sitting, session),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = self._wait(process, self._plan.prime_timeout if session is None else self._plan.timeout)
            finally:
                # the whole group goes, whatever its leader did: compile workers (ptxas, triton's) outlive a pytest
                # that exited or was interrupted, and would keep the device into the next sitting
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
        line = {
            "campaign": self._plan.campaign,
            "sitting": sitting.label(),
            "session": None if session is None else str(session),
            "started": started,
            "seconds": round(time.monotonic() - began, 1),
            "returncode": code,
            "rows": self._rows(files),
            "log": str(log_path),
        }
        with self._ledger.open("a") as ledger:
            ledger.write(json.dumps(line) + "\n")
        ended = "timeout" if code is None else code
        log.info("%s %s: %s, %d rows in %.0f s", name, sitting.label(), ended, line["rows"], line["seconds"])

    @staticmethod
    def _wait(process: subprocess.Popen[bytes], seconds: float) -> int | None:
        """The sitting's return code, or None when it outlived `seconds`.

        It gets SIGINT then, so pytest writes its rows, and SIGKILL to its whole group a grace later."""
        try:
            return process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=GRACE_SECONDS)
        return None

    def run(self, *, prime: bool = True) -> None:
        """Prime every sitting once, unless `prime` is off, then run each replicate in its drawn order."""
        if self._ledger.exists():
            raise FileExistsError(f"{self._ledger} exists: a campaign runs once into its out, so give it a new seed")
        self._logs.mkdir(parents=True, exist_ok=True)
        if prime:
            for sitting in self._plan.sittings():
                self._sit(sitting, None)
        for replicate in range(self._plan.replicates):
            for order, sitting in enumerate(self._plan.order(replicate)):
                session = Session(
                    campaign=self._plan.campaign, environment=sitting.seat.label, replicate=replicate, order=order
                )
                self._sit(sitting, session)


@value
class Overrides:
    """What a run changes in a plan: device labels, a seed for a replication, and settings over the plan's.

    By default a campaign takes the device labels and the card `kbench.toml` gives the machine it runs on.
    variables: `KEY=VALUE` settings for every sitting, over the plan's and the card's mask."""

    places: Annotated[str | None, cyclopts.Parameter(help="the device labels to run on, over the host's own")] = None
    seed: Annotated[int | None, cyclopts.Parameter(help="a seed in place of the plan's, for a replication")] = None
    variables: Annotated[
        tuple[str, ...], cyclopts.Parameter(help="`KEY=VALUE` set in every sitting over the plan's settings")
    ] = ()

    def applied(self, plan: Plan) -> Plan:
        """`plan` with the host's devices and these overrides over them, a malformed setting refused."""
        if malformed := [text for text in self.variables if "=" not in text]:
            raise ValueError(f"a variable is written KEY=VALUE, not {malformed}")
        _, host = plan.project.host(None)
        card = {"CUDA_VISIBLE_DEVICES": host["device"]} if "device" in host else {}
        settings = dict(plan.variables) | card | dict(text.partition("=")[::2] for text in self.variables)
        places = self.places or host.get("places")
        return replace(
            plan,
            arguments=(*plan.arguments, *(() if places is None else (f"--bench-places={places}",))),
            seed=plan.seed if self.seed is None else self.seed,
            variables=tuple(sorted(settings.items())),
        )


UNCHANGED = Overrides()  # a plan as it is written, on the host's own devices


@APP.command(name="run")
def run_campaign(
    plan: Annotated[Path, cyclopts.Parameter(help="the campaign's TOML plan")],
    *,
    prime: Annotated[bool, cyclopts.Parameter(help="run every sitting once unrecorded first")] = True,
    dry: Annotated[bool, cyclopts.Parameter(help="log every replicate's order and run nothing")] = False,
    overrides: Annotated[Overrides, cyclopts.Parameter(name="*")] = UNCHANGED,
) -> None:
    """Run the campaign a plan describes on this machine."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    loaded = overrides.applied(Plan.load(plan, system=platform.system()))
    if dry:
        for replicate in range(loaded.replicates):
            log.info("r%d: %s", replicate, ", ".join(sitting.label() for sitting in loaded.order(replicate)))
        return
    Campaign(loaded).run(prime=prime)


@APP.command(name="submit")
def submit_campaign(
    plan: Annotated[Path, cyclopts.Parameter(help="the campaign's TOML plan, relative to the workspace root")],
    *,
    on: Annotated[str, cyclopts.Parameter(help="the mb hosts, comma-separated; one job each")],
    seed: Annotated[int | None, cyclopts.Parameter(help="a seed in place of the plan's, for a replication")] = None,
) -> None:
    """Run the campaign on every named mb host, one job each.

    Each host's rows come home into the plan's folder."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    loaded = Plan.load(plan, system="Linux")
    command = f"mb run kbench campaign run {plan}" + ("" if seed is None else f" --seed {seed}")
    jobs = [part for host in on.split(",") for part in ("--job", f"{host}:{command}")]
    subprocess.run(
        ["mb", "job", "submit", "--name", f"kbench-campaign-{loaded.name}", "--walltime", JOB_WALLTIME,
         "--fetch", str(loaded.out), "--yes", *jobs],
        check=True,
    )  # fmt: skip
