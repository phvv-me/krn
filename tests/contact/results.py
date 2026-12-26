"""The lines that runs of programs leave in files, one a program and size, and the numbers that they add up to."""

import json
import tomllib
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from .programs import Computation

FLOOR = 5.0
NEAR = 1.5
YARDSTICK = Path(__file__).with_name("best.toml")

type Cell = tuple[str, str, str, str]
type Row = dict[str, str | float]


def best(folder: Path, known: Sequence[Computation]) -> Mapping[tuple[str, ...], float]:
    """The best time of each computation, size and device.

    It is that of `YARDSTICK`, or a better one that krn reached in a folder of results beside `folder`."""
    found = defaultdict[tuple[str, ...], float](lambda: float("inf"))
    for arch, times in tomllib.loads(YARDSTICK.read_text()).items():
        if isinstance(times, Mapping):
            found |= {
                (arch, each.title, json.dumps(size)): us
                for each in known
                for size, us in zip(each.sizes, times.get(each.title, ()), strict=False)
            }
    for row in (row for path in folder.parent.glob("*/*.jsonl") for row in rows(path)):
        found[cell(row)[:3]] = min(found[cell(row)[:3]], float(row.get("us", float("inf"))))
    return found


def cell(row: Mapping[str, str | float]) -> Cell:
    """What a line of results is about: the device, the computation, the size and the program."""
    return str(row["arch"]), str(row["title"]), str(row["size"]), str(row["program"])


def failures(found: Sequence[Row], meaningless: Collection[tuple[str, str]]) -> list[str]:
    """What the check fails on, a line for each program.

    One that is `meaningless` has to be refused, and any other to run right, unless its refusal is `listed`."""

    def is_wanted(row: Row) -> bool:
        apart = (row["title"], row["program"]) in meaningless
        return bool(apart or row["listed"]) if row["state"] == "refused" else row["state"] == "right" and not apart

    wrong = [row for row in found if not is_wanted(row)]
    return [*dict.fromkeys(f"{r['arch']}: {r['title']} [{r['program']}] is {r['state']}: {r['note']}" for r in wrong)]


def measured(found: Sequence[Row], times: Mapping[tuple[str, ...], float]) -> str:
    """The four numbers of one device, and how near its programs come to the best `times`."""
    states, spellings = Counter(row["state"] for row in found), defaultdict[str, list[float]](list)
    for row in found:
        slower = max(float(row["us"]), FLOOR) / max(times[cell(row)[:3]], FLOOR) if "us" in row else float("inf")
        spellings[str(row["title"])].append(slower)
    even = sum(max(each) <= NEAR for each in spellings.values())
    speed = sum(1 / slower for each in spellings.values() for slower in each) / len(found)
    return (
        f"{states['wrong'] + states['crashed']} wrong or crashed, {states['right'] / len(found):.0%} of {len(found)} "
        f"right, {speed:.0%} of the best speed, {even} of {len(spellings)} computations right and within {NEAR} times "
        "of it in every spelling"
    )


def rows(results: Path) -> list[Row]:
    """The last line of each program and size in a file of results."""
    lines = results.read_text().splitlines() if results.exists() else []
    return [*{cell(row): row for row in map(json.loads, lines)}.values()]


def steady(found: Sequence[Row], plain: Sequence[Row]) -> str:
    """How many rewrites leave a program that runs right as it was in `plain`."""
    before = {cell(row): float(row["us"]) for row in plain if "us" in row}
    kept = defaultdict[str, list[bool]](list)
    for row in found:
        arch, title, size, program = cell(row)
        name, _, change = program.partition(", ")
        if (us := before.get((arch, title, size, name))) is not None:
            kept[change].append("us" in row and max(float(row["us"]), FLOOR) <= NEAR * max(us, FLOOR))
    worst = min(kept, key=lambda change: sum(kept[change]) / len(kept[change]))
    return (
        f"{sum(map(sum, kept.values()))} of {sum(map(len, kept.values()))} rewrites change nothing; "
        f"the worst is `{worst}`, {sum(kept[worst])} of {len(kept[worst])}"
    )
