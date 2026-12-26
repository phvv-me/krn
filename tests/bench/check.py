"""Check krn's version of every leaderboard folder once on each device of this host, against the folder's reference.

It times nothing. This is the gate of a change to krn: what a user writes, on every device."""

import logging
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cyclopts

BENCH = Path(__file__).parent
APP = cyclopts.App(help=__doc__)
LOG = logging.getLogger(__name__)
COMPILE_SECONDS = 10
FLAGS = "--bench-languages=krn", "--bench-disable", "--bench-no-lock", "-p", "no:cacheprovider", "-rfE"
SECONDS = 1200
SHOWN = 4000


def _passes(folder: Path, size: str, jobs: int) -> bool:
    """Whether every case of a folder is right, each folder in a process of its own.

    A folder with one fixed size is checked at that one. A first call shares the host with those of the other `jobs`, so
    its bound is that many times a lone session's."""
    size = tomllib.loads((folder / "common.toml").read_text()).get("fixed_size", size)
    asked = f"--bench-size={size}", f"--bench-compile-seconds={COMPILE_SECONDS * jobs}"
    command = sys.executable, "-m", "pytest", "-c", BENCH / "pytest.ini", folder, *asked, *FLAGS
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=SECONDS, check=False)
    except subprocess.TimeoutExpired:
        LOG.error("%s took over %d s", folder.name, SECONDS)
        return False
    if done.returncode:
        LOG.error("%s failed:\n%s", folder.name, done.stdout[-SHOWN:])
    else:
        LOG.info("%s: %s", folder.name, done.stdout.strip().rpartition("\n")[-1])
    return not done.returncode


@APP.default
def check(*folders: str, size: str = "small", jobs: int = 4) -> None:
    """Check the named folders, or all of them.

    size: the size presets to run, separated by commas.
    jobs: the folders that run side by side."""
    named = [BENCH / name for name in folders] or [found.parent for found in sorted(BENCH.glob("*/common.toml"))]
    with ThreadPoolExecutor(jobs) as pool:
        passed = [*pool.map(partial(_passes, size=size, jobs=jobs), named)]
    failed = [folder.name for folder, fine in zip(named, passed, strict=True) if not fine]
    LOG.info("%d of %d folders pass", len(named) - len(failed), len(named))
    if failed:
        raise SystemExit(f"these folders fail: {', '.join(failed)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    APP()
