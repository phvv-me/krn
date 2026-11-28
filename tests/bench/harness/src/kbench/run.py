"""`kbench run`: time chosen examples, languages and inputs on one machine, here or on an mb host, and show the rows.

A run is one process per environment its languages need (`kbench.toml`), one after another so no two time at once,
writing into one folder of the project's runs. On a host it is one mb job, whose record, receipts and fetched rows mb
keeps; here it runs under `mb run`. Either way the rows land in that folder and the table is logged:

    mb run kbench run L1_023 GM_03 --on pedro-cvlab --languages krn,triton --size kb --seed 7
    mb run kbench run E1_exp --set n=4096 --profile          # this machine
    mb run kbench show                                         # the last run's table again
"""

import json
import logging
import platform
import subprocess
import time
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import cyclopts

from . import languages
from ._values import value
from .common import SET, Common
from .project import Project

log = logging.getLogger("kbench.run")
PROJECT = Path("krn/krn.py")  # the workspace's one kbench project, relative to the workspace root
HOST_SYSTEM = "Linux"  # every mb host that times kernels is Linux; this machine reads its own
SLACK_SECONDS = 600  # a job's walltime over its run's timeout: the environments' start and the mirror
RUN_SECONDS = 3600.0  # the default time a whole run may take
SECONDS_PER_HOUR = 3600
NS_PER_US = 1e3
UNTIMED = 1e30  # where a row without a time sorts: after every timed one
COMPARABLE = 1.10  # krn is comparable when its steady time is at most this many times the fastest competitor's


@cyclopts.Parameter(name="*")
@value
class Options:
    """Where and how a run times its examples."""

    on: Annotated[str | None, cyclopts.Parameter(help="the mb hosts, comma-separated; this machine when unset")] = None
    device: Annotated[str | None, cyclopts.Parameter(help="the card, by index or UUID, over the host's own")] = None
    languages: Annotated[str | None, cyclopts.Parameter(help="comma-separated languages; the project's when unset")] = (
        None
    )
    size: Annotated[str | None, cyclopts.Parameter(help="the size classes to run exactly, as small,kb")] = None
    named: Annotated[
        str | None, cyclopts.Parameter(name="--set", help="one size over the largest class, as n=4096,m=8")
    ] = None
    seed: Annotated[int | None, cyclopts.Parameter(help="the seed of the inputs over the example's")] = None
    profile: Annotated[bool, cyclopts.Parameter(help="attach the kernels and device time of each call")] = False
    compile_seconds: Annotated[
        float | None, cyclopts.Parameter(help="the compile bound over the protocol's, to fill caches")
    ] = None
    timeout: Annotated[float, cyclopts.Parameter(help="seconds the whole run may take")] = RUN_SECONDS
    into: Annotated[
        str | None, cyclopts.Parameter(help="the run's folder name, which a host's job is given by the run it serves")
    ] = None

    def arguments(self, examples: Sequence[Path], chosen: Sequence[str], places: str | None, out: str) -> list[str]:
        """The pytest arguments that time the languages `chosen` of `examples` on `places`.

        The rows go into `out`."""
        options = {
            "--bench-languages": ",".join(chosen),
            "--bench-places": places,
            "--bench-size": self.size,
            "--bench-set": self.named,
            "--bench-seed": self.seed,
            "--bench-compile-seconds": self.compile_seconds,
            "--bench-json": out,
        }
        flags = ["--bench-profile"] if self.profile else []
        named = [f"{key}={setting}" for key, setting in options.items() if setting is not None]
        # one line a failure: the rows carry the error, and the long form of an overrun raised inside a CUDA call
        # (its frames' locals) has ended a session before it wrote its rows (RTX 4090, 2026-11-24)
        quiet = ["-q", "-p", "no:cacheprovider", "-W", "ignore", "--tb=line"]
        return [*map(str, examples), *named, *flags, *quiet]

    def forwarded(self) -> list[str]:
        """These options as a host's job takes them, the hosts and the run's folder left out."""
        options = {
            "--device": self.device,
            "--languages": self.languages,
            "--size": self.size,
            "--set": self.named,
            "--seed": self.seed,
            "--compile-seconds": self.compile_seconds,
            "--timeout": self.timeout,
        }
        flags = ["--profile"] if self.profile else []
        return [*(f"{key}={setting}" for key, setting in options.items() if setting is not None), *flags]


DEFAULTS = Options()  # a run on this machine, of the project's languages at their default sizes


class Runner:
    """Runs examples of one project on one machine: an mb host, or this machine when `host` is None.

    `start` submits the host's job, or runs here to the end; `finish` waits for the job and brings its rows home, so
    a run over several hosts starts every job before it waits on any."""

    @staticmethod
    def _keep(out: Path) -> None:
        """Give a local run's rows to the lake.

        A lake that does not answer leaves them in the tree, as the warning says."""
        kept = subprocess.run(["mb", "data", "lake", "ingest", str(out)], capture_output=True, text=True, check=False)
        if kept.returncode:
            log.warning("the lake kept nothing of %s (%s); the rows stay in the tree", out, kept.stderr.strip()[-200:])

    def __init__(self, project: Project, options: Options, host: str | None) -> None:
        self._project = project
        self._options = options
        self._remote = host is not None
        self._host, settings = project.host(host)
        self._places = settings.get("places")
        self._device = options.device or settings.get("device")
        self._handle: str | None = None
        self.out = project.runs / (options.into or f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{self._host}")
        # written beside the folder, moved in at the end: mb fetches a running job's half-written files
        self._staging = self.out.with_name(self.out.name + ".writing")

    def _scripts(self, examples: Sequence[Path]) -> list[str]:
        """One shell line an environment and example, each timing the chosen languages that environment holds."""
        system = HOST_SYSTEM if self._remote else platform.system()
        chosen = self._options.languages.split(",") if self._options.languages else self._project.languages
        groups: dict[str, list[str]] = {}
        for language in chosen:
            groups.setdefault(self._project.environment(language, system=system).name, []).append(language)
        variables = {} if self._device is None else {"CUDA_VISIBLE_DEVICES": self._device}
        rows = f"{self._staging.relative_to(self._project.root)}/"  # pytest runs in the project folder
        environments = {env.name: env for env in self._project.environments}
        # one process an example, so an item stuck in native code, whose watchdog ends its process, costs one example
        return [
            environments[name].script(
                self._project, self._options.arguments([example], names, self._places, rows), variables
            )
            for name, names in groups.items()
            for example in examples
        ]

    def finish(self) -> None:
        """Wait for the host's job to settle and bring its rows home into the tree.

        A local run is already done."""
        if self._handle is None:
            return
        seconds = self._options.timeout + SLACK_SECONDS
        subprocess.run(["mb", "job", "show", self._handle, "--wait", "--timeout", f"{seconds:.0f}"], check=False)
        subprocess.run(["mb", "job", "list"], capture_output=True, check=False)  # settles the job, fetching its rows
        subprocess.run(["mb", "data", "lake", "materialize", str(self.out)], check=False)  # the tree reads the lake's

    def start(self, names: Sequence[str], examples: Sequence[Path]) -> None:
        """Submit the job that times `examples` (named `names`) on the host, or time them here to the end.

        A host's job is this run again on the host, into the same folder, so no script of hundreds of lines is
        shipped; here each example's processes run one after another within the run's time."""
        if self._remote:
            self._submit(names)
            return
        self._staging.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self._options.timeout
        for line in self._scripts(examples):
            with suppress(subprocess.TimeoutExpired):
                subprocess.run(["sh", "-c", line], timeout=max(deadline - time.monotonic(), 1.0), check=False)
        self.out.mkdir(parents=True, exist_ok=True)
        for path in self._staging.iterdir():
            path.replace(self.out / path.name)
        self._staging.rmdir()
        if self._options.into is None:  # a host's job has no lake; the run it serves fetches its folder
            self._keep(self.out)

    def _submit(self, names: Sequence[str]) -> None:
        """Submit this run to the host as one mb job that runs it there into the same folder."""
        hours, rest = divmod(int(self._options.timeout + SLACK_SECONDS), SECONDS_PER_HOUR)
        walltime = f"{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"
        command = ["mb", "run", "kbench", "run", *names, *self._options.forwarded(), f"--into={self.out.name}"]
        submitted = subprocess.run(
            ["mb", "job", "submit", "--on", self._host, "--name", f"kbench-{self.out.name}", "--walltime", walltime,
             "--fetch", str(self.out), "--yes", "--json", *command],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        self._handle = json.loads(submitted.stdout.strip().splitlines()[-1])["id"]
        log.info("submitted %s on %s as job %s", self.out.name, self._host, self._handle)


def run_examples(
    examples: Annotated[tuple[str, ...], cyclopts.Parameter(help="example folders, or the one folder each begins")],
    options: Options = DEFAULTS,
) -> None:
    """Time the examples' versions on each named host, or here, and log the table of each host's rows."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    project = Project.load(PROJECT)
    folders = tuple(folder for name in examples for folder in project.select(name))
    if options.named is not None:  # an axis an example lacks is refused here, before a job starts
        for folder in folders:
            Common.load(project.root / folder).at(SET + options.named)
    runners = [Runner(project, options, host) for host in (options.on.split(",") if options.on else [None])]
    for runner in runners:
        runner.start(examples, folders)
    for runner in runners:
        runner.finish()
        log.info("%s\n%s", runner.out, _render(runner.out))


def show_run(
    run: Annotated[str | None, cyclopts.Parameter(help="a run's folder name; the latest when unset")] = None,
) -> None:
    """Log the table of a run's rows."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runs = Project.load(PROJECT).runs
    out = runs / run if run else max(runs.iterdir(), key=lambda path: path.name)
    log.info("%s\n%s", out, _render(out))


def _render(out: Path) -> str:
    """The table of the timed rows in `out`, by example, size and speed.

    Each row shows its steady time and its ratio to the fastest correct competitor of its cell, krn's own excluded."""
    rows = [
        row
        for path in sorted(out.glob("*.json"))
        for row in json.loads(path.read_text())
        if row.get("kind") != "tokens" and "status" in row
    ]
    best: dict[tuple[str, str, str], float] = {}
    for row in rows:
        row["steady_us"] = (
            None if (ns := row.get("steady_median_ns") or row.get("median_ns")) is None else ns / NS_PER_US
        )
        cell = (row["example"], row["size_class"], row.get("dtype") or "")
        if row["steady_us"] is not None and row["status"] == "correct" and not languages.is_ours(row["language"]):
            best[cell] = min(best.get(cell, float("inf")), row["steady_us"])
    rows.sort(key=lambda row: (row["example"], row["size_class"], row.get("dtype") or "", row["steady_us"] or UNTIMED))
    lines = [_score(rows, best)]
    lines.append(
        f"{'example':34} {'size':8} {'type':14} {'language':14} {'status':10} {'steady us':>11} {'x best':>7}  error"
    )
    for row in rows:
        reference = best.get((row["example"], row["size_class"], row.get("dtype") or ""))
        steady = row["steady_us"]
        ratio = "" if steady is None or reference is None else f"{steady / reference:.2f}"
        shown = "" if steady is None else f"{steady:.1f}"
        lines.append(f"{row['example'][:34]:34} {row['size_class'][:8]:8} {(row.get('dtype') or '')[:14]:14} "
                     f"{row['language']:14} {row['status']:10} "
                     f"{shown:>11} {ratio:>7}  {(row.get('error') or '')[:70]}")  # fmt: skip
    return "\n".join(lines)


def _score(rows: list[dict], best: dict[tuple[str, str, str], float]) -> str:
    """How many of the examples krn is comparable on, the program's count (roadmap #kernel-rounds).

    An example counts when every krn row of it is `correct` and, at each number type, its timed size (every class but
    `small`) is at most COMPARABLE times the fastest correct competitor's steady time there."""
    ours: dict[str, list[dict]] = {}
    for row in rows:
        if languages.is_ours(row["language"]):
            ours.setdefault(row["example"], []).append(row)
    counted = 0
    for krn in ours.values():
        timed = [row for row in krn if row["size_class"] != "small"] or krn
        within = all(
            row["steady_us"] is not None
            and (reference := best.get((row["example"], row["size_class"], row.get("dtype") or ""))) is not None
            and row["steady_us"] <= COMPARABLE * reference
            for row in timed
        )
        counted += within and all(row["status"] == "correct" for row in krn)
    rule = f"at most {COMPARABLE:.2f} x the fastest competitor at every type, correct at every size"
    return f"krn comparable ({rule}): {counted} of {len(ours)}"
