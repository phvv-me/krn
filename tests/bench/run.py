"""Run each leaderboard problem in its own pytest process on this host."""

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
import tomllib
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

BENCH = Path(__file__).resolve().parent
WORKER_FAILURES = {signal.SIGABRT, signal.SIGBUS, signal.SIGFPE, signal.SIGILL, signal.SIGKILL, signal.SIGSEGV}


class StartedItems:
    """Record the cells this supervisor has handed to pytest in this invocation."""

    def __init__(self, journal: Path) -> None:
        self.journal = journal

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        with self.journal.open("a") as arguments:
            arguments.write(f"--deselect={nodeid}\n")


def run_case(arguments: list[str], seconds: float = 180) -> int:
    """After a stuck or crashed worker, run the unattempted cells in a fresh interpreter."""
    with TemporaryDirectory(prefix="krn-pytest-") as directory:
        journal = Path(directory) / "started"
        journal.touch()
        command = [sys.executable, str(BENCH / "run.py"), "--pytest-worker", str(journal), *arguments]
        deadline = time.monotonic() + seconds
        last_size = status = 0
        while True:
            with subprocess.Popen(command, start_new_session=True) as worker:
                try:
                    code = worker.wait(timeout=max(0, deadline - time.monotonic()))
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                    with suppress(ProcessLookupError):
                        os.killpg(worker.pid, signal.SIGKILL)
                    worker.wait()
                    if isinstance(error, KeyboardInterrupt):
                        raise
                    logging.error("Problem exceeded %.2f s. Resume from completed receipts.", seconds)
                    return 124
            if code == 2 or (code < 0 and -code not in WORKER_FAILURES):
                return code
            status = max(status, 128 - code if code < 0 else code)
            if code != os.EX_TEMPFAIL and -code not in WORKER_FAILURES:
                return status
            size = journal.stat().st_size
            if size == last_size:
                return status
            last_size = size
            logging.warning("Pytest worker exited with %d; continuing with its unattempted cells", code)


def main(args: list[str]) -> int:
    from tests.bench.harness.src.kbench import resume
    from tests.bench.harness.src.kbench.common import Common
    from tests.bench.harness.src.kbench.records import Session
    from tests.bench.harness.src.kbench.sparsity import MODES

    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="Other options pass through to pytest. Use --collect-only to preview the selected cells. "
        "Run mb run --env krn pytest krn/krn.py/tests/bench --help for pytest and benchmark options.",
    )
    families = tomllib.loads((BENCH / "families.toml").read_text())["family"]
    folders = [name for names in families.values() for name in names]
    if len(families) != 50 or sorted(folders) != sorted(p.parent.name for p in BENCH.glob("*/common.toml")):
        parser.error("families.toml must assign every folder exactly once across 50 families")
    parser.add_argument("--family", choices=sorted(families), help="Share a single budget across this family")
    parser.add_argument("--problem-seconds", type=int, default=180, help="Wall budget per case across retries")
    parser.add_argument("--shard", help="one of N disjoint parts for a time-limited allocation, written I/N")
    parser.add_argument("--bench-sparsity", choices=(*MODES, "all", "dense"))
    parser.add_argument("--bench-operation", help="only the cases belonging to this operation")
    parser.add_argument("--bench-problem", help="only the case with this name")
    parser.add_argument("--bench-set", help="run cases that accept these explicit dimensions")
    parser.add_argument("--bench-size", help="run cases that define one of these size presets")
    parser.add_argument("--bench-resume", action="store_true", help="resume verified cells and run older cases first")
    parser.add_argument("--bench-json", metavar="PATH", help="the pytest receipt destination")
    parser.add_argument("--bench-session", type=Session.parse, help="the pytest campaign:environment:replicate:order")
    options, pytest_args = parser.parse_known_args(args)
    if options.problem_seconds <= 0:
        parser.error("--problem-seconds must be positive")
    first, step = 1, 1
    if options.shard:
        try:
            first, step = map(int, options.shard.split("/"))
        except ValueError:
            parser.error("--shard requires I/N")
        if not 1 <= first <= step:
            parser.error("--shard requires 1 <= I <= N")
    dimensions, presets = options.bench_set, options.bench_size
    problems = [
        case
        for manifest in sorted(BENCH.glob("*/common.toml"))
        if not options.family or manifest.parent.name in families[options.family]
        for case in Common.matching(
            manifest.parent,
            name=options.bench_problem,
            operation=options.bench_operation,
            dimensions=dimensions,
            presets=presets,
        )
    ]
    if options.bench_sparsity:
        compressed = options.bench_sparsity != "dense"
        problems = [case for case in problems if bool(case.sparse_input) == compressed]
        pytest_args.append(f"--bench-sparsity={options.bench_sparsity}")
    if not problems:
        filters = [
            value
            for value in (options.bench_problem, options.bench_operation, options.bench_sparsity, dimensions, presets)
            if value
        ]
        parser.error(f"no leaderboard cases match {', '.join(filters)!r}")
    if options.family:
        problems.sort(key=lambda case: families[options.family].index(case.folder.name))
    selected = problems[first - 1 :: step]
    if not selected:
        parser.error(f"shard {first}/{step} has no cases (matched {len(problems)} before sharding)")
    if options.bench_json is not None:
        pytest_args.append(f"--bench-json={options.bench_json}")
    if options.bench_session is not None:
        pytest_args.append(f"--bench-session={options.bench_session}")
    if options.bench_resume:
        if not options.bench_json:
            parser.error("--bench-resume needs a receipt destination (--bench-json)")
        pytest_args.append("--bench-resume")
        if len(selected) > 1:
            folder = resume.output_folder(options.bench_json)
            root = os.environ.get("MB_CHECKPOINT")
            archived = resume.Checkpoint(Path(root), folder).files() if root else ()
            try:
                activity = resume.history(folder, archived=archived, session=options.bench_session)
            except (ValueError, OSError) as error:
                parser.error(f"could not read leaderboard receipts in {folder}: {error}")
            selected.sort(key=lambda case: activity.last_run(case.folder.name, case.name))
    if dimensions is not None:
        pytest_args.append(f"--bench-set={dimensions}")
    if presets is not None:
        pytest_args.append(f"--bench-size={presets}")
    status = 0
    deadline = time.monotonic() + options.problem_seconds
    for case in selected:
        seconds = deadline - time.monotonic() if options.family else options.problem_seconds
        if seconds <= 0:
            logging.error("Family budget exhausted before %s. Resume from completed receipts.", case.name)
            return 124
        logging.info("Running %s / %s", case.folder.name, case.name)
        code = run_case(
            ["-c", str(BENCH / "pytest.ini"), str(case.folder), f"--bench-problem={case.name}", *pytest_args], seconds
        )
        if code == 2:
            return code
        if code < 0:
            return 128 - code
        status = max(status, code)
    return status


if __name__ == "__main__":
    sys.path.insert(0, str(BENCH.parents[1]))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if sys.argv[1:2] == ["--pytest-worker"]:
        import pytest

        journal = Path(sys.argv[2])
        sys.exit(pytest.main([*sys.argv[3:], f"@{journal}"], plugins=[StartedItems(journal)]))
    sys.exit(main(sys.argv[1:]))
