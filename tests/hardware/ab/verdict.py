"""The verdict of one A/B on every device of devices.toml, by BEST (`kbench.report.best`, CONTRIBUTING rule 54).

A cell is one device's probe and each side's panel process in a round is one of its processes: the log of the median of
its batches, with that median's standard error. One fit takes every device. A cell's speedup is side a's typical time
over side b's, above 1 when b is faster, and its verdict is BEST's: its 95% HDI against the 1% region of practical
equivalence. A device is slower when one of its cells is: BEST models each cell's processes apart, so a mean over a
device's cells would divide away the slowness that one process shares across its cells (it read +20% faster on the M4
Pro in an A/A run). An A/A run (both sides one tree) calibrates the gate: it holds when no cell comes out faster or
slower. A required device without rows leaves the verdict incomplete unless --without names it. Exit status 0 when no
cell is slower, 1 when one is, 2 when the verdict is incomplete.

argv: the A/B's name, then `--without <device>` as often as needed. Reads
`evidence/bench/ab/<name>/<host>/<device>/rows.jsonl`, which collection keeps in the lake (`mb data lake materialize`
first).
"""

import json
import logging
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from kbench.report.best import MEDIAN_ERROR, Estimate, Posterior, Process

HERE = Path(__file__).parent
EVIDENCE = HERE.parents[2] / "evidence" / "bench" / "ab"
CLOCK_SHARE = 0.9
SLOWER = "slower"
VERDICTS = ("faster", SLOWER, "equivalent", "undecided")

log = logging.getLogger(__name__)


def main(argv: Sequence[str]) -> int:
    without = {value for option, value in zip(argv[1::2], argv[2::2], strict=True) if option == "--without"}
    processes = _processes(argv[0])
    cells = {(item.device, item.example) for item in processes}
    for device, example in sorted(cells):
        pairs = [
            {
                item.session
                for item in processes
                if item.device == device and item.example == example and item.version == side
            }
            for side in ("a", "b")
        ]
        if min(map(len, pairs)) < 2:
            log.error("incomplete: %s %s needs two processes per side after clock filtering", device, example)
            return 2
    if not cells:
        log.error("incomplete: no observations")
        return 2
    posterior = Posterior(processes)
    found = sorted({process.device for process in processes})
    slower = False
    for device in found:
        cells = [cell for cell in posterior.cells if cell[0] == device]
        compared = (posterior.compare(cell, first="b".__eq__, second="a".__eq__) for cell in cells)
        slower |= _has_slower(device, [estimate for estimate in compared if estimate is not None])
    log.info("left out: %s", ", ".join(sorted(without)) or "none")
    if missing := [device for device in _required() if device not in found and device not in without]:
        log.info("incomplete: no rows from %s", ", ".join(missing))
        return 2
    log.info("verdict: %s", "slower on a device" if slower else "no device slower")
    return int(slower)


def _off_clock(rows: Sequence[dict]) -> list[dict]:
    """The rows timed under CLOCK_SHARE of their cell's top clock, each device's count logged.

    A cell's top clock is the highest any of its processes reached. A GPU whose clock follows its load times a probe at
    the clock its process's earlier work left (the M4 Pro's 338 or 1578 MHz)."""
    top: dict[tuple[str, str], float] = {}
    for row in rows:
        if row.get("clock_mhz"):
            cell = row["device"], row["probe"]
            top[cell] = max(top.get(cell, 0.0), row["clock_mhz"])
    slow = [
        row
        for row in rows
        if (clock := row.get("clock_mhz")) and clock < CLOCK_SHARE * top[row["device"], row["probe"]]
    ]
    for device in sorted({row["device"] for row in slow}):
        count = sum(row["device"] == device for row in slow)
        log.info(
            "%-16s %d processes left out, under %.0f%% of their cell's top clock", device, count, CLOCK_SHARE * 100
        )
    return slow


def _percent(speedup: float) -> str:
    return f"{speedup - 1:+7.2%}"


def _processes(name: str) -> list[Process]:
    """Each panel process of the A/B `name` as a BEST process, but those off clock (`_off_clock`).

    A side is a version, and each side's process in a round is one of its processes."""
    rows = [
        json.loads(line)
        for path in sorted((EVIDENCE / name).glob("*/*/rows.jsonl"))
        for line in path.read_text().splitlines()
    ]
    if len({row.get("protocol", "legacy") for row in rows}) > 1:
        raise ValueError("A/B rows mix timing protocols")
    slow = _off_clock(rows)
    processes = []
    for row in rows:
        if row not in slow:
            logs = np.log(np.asarray(row["us"], dtype=float) * 1e3)
            median = np.median(logs)
            processes.append(
                Process(
                    device=str(row["device"]),
                    example=str(row["probe"]),
                    dtype="float32",
                    size_class="",
                    harness="ab-panel",
                    version=str(row["side"]),
                    code=None,
                    session=f"{name}:{row['side']}:{row['round']}",
                    log_median=float(median),
                    log_error=float(MEDIAN_ERROR * np.median(np.abs(logs - median)) / np.sqrt(len(logs))),
                    campaign=name,
                    drifted=False,
                    bytes=0.0,
                    memory=None,
                )
            )
    return processes


def _has_slower(device: str, estimates: Sequence[Estimate]) -> bool:
    """Whether one of the device's cells is slower.

    Logs how many cells each verdict holds, then the cells that came out faster or slower."""
    counts = {verdict: sum(estimate.verdict == verdict for estimate in estimates) for verdict in VERDICTS}
    log.info("%-16s %s", device, "  ".join(f"{count} {verdict}" for verdict, count in counts.items()))
    for estimate in estimates:
        if estimate.verdict in {"faster", SLOWER}:
            log.info(
                "    %-28s %s [%s, %s] %-10s %10.2f -> %10.2f us",
                estimate.example,
                _percent(estimate.speedup),
                _percent(estimate.low),
                _percent(estimate.high),
                estimate.verdict,
                estimate.second_ns / 1e3,
                estimate.first_ns / 1e3,
            )
    return counts[SLOWER] > 0


def _required() -> list[str]:
    devices = tomllib.loads((HERE / "devices.toml").read_text())["devices"]
    return [str(entry["name"]) for entry in devices if entry.get("required", True)]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main(sys.argv[1:]))
