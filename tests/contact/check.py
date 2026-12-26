"""Run ordinary programs as their authors first wrote them, and measure what krn makes of them.

The leaderboard holds krn's own best version of a problem, so it cannot show what happens to anybody else's. These
programs come from writers who knew Python, NumPy and one page about krn, each computation in several styles. Python is
the referee (`meaning.py`). Four numbers count: programs that give a wrong value, which must be none; programs that run
right; computations whose every spelling is right and near the best time; and rewrites that change nothing
(`rewrites.py`).

The check fails where a program is wrong or ends its process, where its first call takes more than 20 seconds, where one
is refused that its computation does not name in `refused`, and where one runs that has no meaning, since its passes
depend on each other. `--random` adds programs that nobody wrote (`sharing.py`), which krn may refuse but never get
wrong."""

import logging
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cyclopts

import krn

from .meaning import disputes
from .programs import Computation, computations, files
from .results import Row, best, failures, measured, rows, steady
from .sharing import written

APP = cyclopts.App(help=__doc__)
LOG = logging.getLogger(__name__)
PROCESS_SECONDS = 1500


def _finished(file: Path, results: Path, arch: str, *, rewrites: bool) -> list[Row]:
    """Every line of one file on one device.

    A program that crashes ends its process, and the next one leaves it out."""
    flags = ["--rewrites"] if rewrites else []
    command = sys.executable, "-m", "tests.contact.worker", str(file), arch, str(results), *flags
    count = -1
    while count < (count := len(rows(results))):
        try:
            ended = subprocess.run(command, timeout=PROCESS_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            LOG.warning("%s on %s took over %d s, so it goes on after that program", file.stem, arch, PROCESS_SECONDS)
        else:
            if not ended.returncode:
                return rows(results)
    raise SystemExit(f"{file.stem} on {arch} ends before its next program; run it alone: {' '.join(command)}")


def _all_ran(asked: Iterable[Path], arch: str, results: Path, jobs: int, *, rewrites: bool = False) -> list[Row]:
    """Every line of several files on one device, run side by side from the start."""
    kept = {file: results / f"{file.stem}-{arch}{'-again' if rewrites else ''}.jsonl" for file in asked}
    for each in kept.values():
        each.unlink(missing_ok=True)
    with ThreadPoolExecutor(jobs) as pool:
        ran = pool.map(partial(_finished, arch=arch, rewrites=rewrites), kept, kept.values())
        return [row for found in ran for row in found]


def _meaningless(known: Sequence[Computation]) -> frozenset[tuple[str, str]]:
    """The programs whose passes depend on each other, which krn has to refuse.

    Any other dispute with Python ends the check."""
    apart = {(each.title, name): disputes(each, body) for each in known for name, body in each.programs.items()}
    listed = {(each.title, name) for each in known for name in each.refused}
    if wrong := [f"{key[0]} [{key[1]}]: {why}" for key, why in apart.items() if why and key not in listed]:
        raise SystemExit("Python itself does not agree with these programs:\n" + "\n".join(wrong))
    return frozenset(key for key, why in apart.items() if why)


def _tried(count: int, seed: int, arch: str, results: Path, jobs: int) -> list[str]:
    """Run random programs whose passes share elements, and tell which of them krn gets wrong."""
    parts = [written(results / f"random{part}.toml", count // jobs, seed * jobs + part) for part in range(jobs)]
    meaningless = _meaningless([each for file in parts for each in computations(file)])
    found = _all_ran(parts, arch, results, jobs)
    states = Counter(row["state"] for row in found)
    LOG.info(
        "%s: of %d random programs %d run right, %d are refused, %d have no meaning, and %d are wrong or crash",
        *(arch, len(found), states["right"], states["refused"], len(meaningless), states["wrong"] + states["crashed"]),
    )
    return failures(found, meaningless)


@APP.default
def check(
    *names: str,
    arch: str = "",
    jobs: int = 4,
    random: int = 0,
    results: Path = Path("evidence/contact/last"),
    rewrites: bool = False,
    seed: int = 0,
) -> None:
    """Check the programs of the named files, or of all of them, on each device of this host.

    arch: the one device to run on.
    jobs: the files that run side by side; timings take turns.
    random: how many random programs to add, from `seed`.
    results: the folder that takes a file of results for each file of programs and device. The best times are those of
    `best.toml`, which other tools set too, and better ones in the folders beside it.
    rewrites: also run every program written again in ways that Python cannot tell apart."""
    held = files(names)
    known = [each for file in held for each in computations(file)]
    meaningless, failed = _meaningless(known), list[str]()
    cells = sum(len(each.programs) * len(each.sizes) for each in known)
    results.mkdir(parents=True, exist_ok=True)
    for each in [arch] if arch else [device.target.arch for device in krn.devices()]:
        plain = _all_ran(held, each, results, jobs)
        if len(plain) != cells:
            raise SystemExit(f"{each}: {len(plain)} results for {cells} cells, so no number would be true")
        LOG.info("%s: %s", each, measured(plain, best(results, known)))
        if rewrites:
            LOG.info("%s: %s", each, steady(_all_ran(held, each, results, jobs, rewrites=True), plain))
        failed += failures(plain, meaningless)
        failed += _tried(random, seed, each, results, jobs) if random else []
    if failed:
        raise SystemExit("\n".join(failed))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    APP()
