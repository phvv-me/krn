"""Give an architecture nobody tuned the schedule rules of its fastest relative and write `src/krn/facts/constants.py`.

`python -m tests.hardware.adopt <folder> <arch> <relative> ...` on the adopting device screens krn alone on every
operation of `OPERATIONS` at three sizes, every float type and every structure: once under the architecture's own rules
and once under each relative's, one kbench process a cell group, the relatives taking turns at the front. Without
relatives it fits the rows `<folder>` already holds, which is how the center reads a screen a job brought home.

For each operation a relative is dropped where any cell the own rules got right is wrong or missing under it. Of the
rest the one with the highest geometric-mean speed over those cells is adopted, when it beats the own rules by more
than the board's 1% equivalence region. A relative already adopted stays unless another beats it by more than that
region, so two that tie do not trade places from one screen to the next. The screen only directs: a paired race
decides each cell afterwards."""

import json
import logging
import os
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping
from math import exp, log
from pathlib import Path

from krn.facts.constants import ADOPTED

from .constants import OPERATIONS, SESSION

logger = logging.getLogger(__name__)

SIZES = (10, 100, 1000)
EQUIVALENT = 1.01
SECONDS = 420
TABLE = Path(__file__).parents[2] / "src/krn/facts/constants.py"

type Cells = dict[tuple[str, str, str], float]


def screen(folder: Path, arch: str, relatives: tuple[str, ...]) -> None:
    """Time each cell group under every rule set, in one process each so no schedule outlives its table."""
    groups = [(operation, size) for operation in OPERATIONS for size in SIZES]
    for turn, (operation, size) in enumerate(groups):
        problem, axis = OPERATIONS[operation]
        order = (arch, *relatives)
        for rules in order[turn % len(order) :] + order[: turn % len(order)]:
            out = folder / rules / operation / str(size)
            out.mkdir(parents=True, exist_ok=True)
            done = subprocess.run(
                [
                    sys.executable,
                    *("-B", "-m", "pytest", "-p", "kbench.plugin", "-p", "tests.hardware.adopt_plugin"),
                    *("-c", "tests/bench/pytest.ini", f"tests/bench/{problem}", f"--bench-problem={problem}"),
                    *("--bench-languages=krn", f"--bench-places={arch}", f"--bench-set={axis}={size}"),
                    *("--bench-structure=all", "-m", "float16 or bfloat16 or float32", f"--bench-seed={7000 + turn}"),
                    *("--bench-compile-seconds=85", f"--bench-session=adopt{rules}:{Path(sys.prefix).name}:1:0"),
                    f"--bench-json={out}/",
                ],
                env={**os.environ, **SESSION, "ADOPT_ARCH": arch, "ADOPT_RULES": rules},
                capture_output=True,
                text=True,
                timeout=SECONDS,
                check=False,
            )
            (folder / f"{rules}-{operation}-{size}.log").write_text(done.stdout + done.stderr)
            logger.info("%s %s %d under %s: exit %d", arch, operation, size, rules, done.returncode)


def timed(folder: Path, operation: str) -> dict[str, Cells]:
    """The sustained nanoseconds of each correct cell of `operation`, by rule set."""
    found: defaultdict[str, Cells] = defaultdict(dict)
    for file in sorted(folder.glob(f"*/{operation}/*/*.json")):
        rules, size = file.parts[-4], file.parts[-2]
        for row in json.loads(file.read_text()):
            if row["status"] == "correct" and row["steady_median_ns"]:
                found[rules][size, row["dtype"], row["structure"]] = row["steady_median_ns"]
    return found


def speeds(folder: Path, arch: str, operation: str) -> dict[str, float]:
    """Each relative's geometric-mean speed over the own rules.

    A relative with a wrong or missing cell is left out."""
    rows = timed(folder, operation)
    own = rows.pop(arch)
    speed = {
        rules: exp(sum(log(own[cell] / cells[cell]) for cell in own) / len(own))
        for rules, cells in rows.items()
        if own.keys() <= cells.keys()
    }
    for rules in rows:
        reach = f"{speed[rules]:.3f}x the own rules" if rules in speed else "dropped, a cell is wrong or missing"
        logger.info("%s %s under %s over %d cells: %s", arch, operation, rules, len(own), reach)
    return speed


def fastest(folder: Path, arch: str) -> dict[str, str]:
    """The relative each operation adopts on `arch`, operations that keep their own rules left out."""
    kept = {}
    for operation in OPERATIONS:
        speed = {arch: 1.0, **speeds(folder, arch, operation)}
        best = max(speed, key=speed.__getitem__)
        held = ADOPTED.get(operation, {}).get(arch, best)
        if held in speed and speed[best] <= speed[held] * EQUIVALENT:
            best = held
        if speed[best] > EQUIVALENT:
            kept[operation] = best
    return kept


def adopted(arch: str, kept: Mapping[str, str]) -> dict[str, dict[str, str]]:
    """`ADOPTED` with the relatives `arch` keeps now in place of those it had."""
    return {
        operation: {
            **{other: held for other, held in ADOPTED.get(operation, {}).items() if other != arch},
            **({arch: kept[operation]} if operation in kept else {}),
        }
        for operation in {**ADOPTED, **kept}
    }


def written(table: Mapping[str, Mapping[str, str]]) -> str:
    """The module's source with `table` as its rows, the docstring and imports kept as they stand."""
    head = TABLE.read_text().partition("ADOPTED:")[0]
    rows = "".join(
        f"    {json.dumps(operation)}: {json.dumps(kept, sort_keys=True)},\n"
        for operation, kept in sorted(table.items())
        if kept
    )
    return f"{head}ADOPTED: Mapping[str, Mapping[str, str]] = {{{chr(10) + rows if rows else ''}}}\n"


def main(folder: Path, arch: str, *relatives: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if relatives:
        screen(folder, arch, relatives)
    TABLE.write_text(written(adopted(arch, fastest(folder, arch))))
    logger.info("wrote %s", TABLE)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
