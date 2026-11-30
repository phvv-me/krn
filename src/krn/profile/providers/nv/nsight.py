import csv
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path

from ...._internals.cuda.toolkit import find, require
from ...._internals.dataclass import value
from ...exceptions import PermissionRefusal
from .refusal import PRIVILEGE_REASON, PRIVILEGE_REMEDY

NO_COUNTERS = "ERR_NVGPUCTRPERM"
STANDALONE = Path("/opt/nvidia/nsight-compute")
SECTIONS = ("SpeedOfLight", "MemoryWorkloadAnalysis", "WarpStateStats", "InstructionStats", "Occupancy", "LaunchStats")
STALL = "smsp__average_warps_issue_stalled_{}_per_issue_active"
# Why a warp that has an instruction does not issue it, as the card counts it: a barrier, a load or store still on its
# way (long scoreboard: global memory; short: shared memory and the matrix unit), a pipe that is full (math: the
# arithmetic and matrix unit; lg: loads and stores; mio: shared memory; tex), a branch, or no turn (not selected).
STALLS = (
    "barrier",
    "branch_resolving",
    "dispatch_stall",
    "drain",
    "lg_throttle",
    "long_scoreboard",
    "math_pipe_throttle",
    "membar",
    "mio_throttle",
    "no_instruction",
    "not_selected",
    "short_scoreboard",
    "sleeping",
    "tex_throttle",
    "wait",
)


def nsys() -> Path:
    """The Nsight Systems executable, refused by name with its remedy when no CUDA toolkit installs one."""
    return require("nsys")


def ncu() -> Path:
    """The Nsight Compute executable: the toolkit's, else the newest standalone install, refused by name with
    neither."""
    if (found := find("ncu")) is not None:
        return found
    installs = STANDALONE.glob("*/ncu")
    newest = max(installs, key=lambda tool: [int(part) for part in re.findall(r"\d+", tool.parent.name)], default=None)
    return newest or require("ncu")


def check_counters(output: str) -> None:
    """Raise the refusal, with the reason and the owner's remedy, when ncu's output names ERR_NVGPUCTRPERM. Other
    output passes."""
    if NO_COUNTERS in output:
        raise PermissionRefusal("Nsight Compute counters", "NVIDIA", PRIVILEGE_REASON, PRIVILEGE_REMEDY)


@value
class KernelCounters:
    """What Nsight Compute measured for one launch of a kernel: every metric of `SECTIONS` by the name ncu gives it, in
    its base unit, and the ones a diagnosis reads first as properties."""

    kernel: str
    metrics: Mapping[str, float]

    @property
    def nanoseconds(self) -> float:
        return self.metrics["Duration"]

    @property
    def instructions(self) -> float:
        """Warp-level instructions executed."""
        return self.metrics["Executed Instructions"]

    @property
    def cycles_per_instruction(self) -> float:
        """Warp cycles an executed instruction: what a warp waits, on memory above all, beside what it computes."""
        return self.metrics["Warp Cycles Per Executed Instruction"]

    @property
    def l1_hit(self) -> float:
        """Percent of loads the first-level cache answered."""
        return self.metrics["L1/TEX Hit Rate"]

    @property
    def l2_hit(self) -> float:
        return self.metrics["L2 Hit Rate"]

    @property
    def occupancy(self) -> float:
        """Percent of the warps a multiprocessor can hold that were active."""
        return self.metrics["Achieved Occupancy"]

    @property
    def threads(self) -> float:
        return self.metrics["Threads"]

    @property
    def registers(self) -> float:
        """Registers a thread, which with shared memory bound the blocks a multiprocessor holds."""
        return self.metrics["Registers Per Thread"]

    @property
    def stalls(self) -> dict[str, float]:
        """The warps stalled for each reason of `STALLS` an active cycle, largest first: what the kernel waits on."""
        found = {reason: self.metrics.get(f"{STALL.format(reason)}.ratio", 0.0) for reason in STALLS}
        return dict(sorted(found.items(), key=lambda item: -item[1]))


def counters(*command: str, timeout: float = 600.0) -> tuple[KernelCounters, ...]:
    """Run `command`, a program and its arguments such as `(sys.executable, "probe.py")`, under Nsight Compute and
    return the counters of every kernel it launches, in launch order. The program runs once and slower than alone,
    so its launches are cold: read the counters to learn what bounds a kernel, and time it without the profiler."""
    sections = [argument for section in SECTIONS for argument in ("--section", section)]
    stalls = ",".join(STALL.format(reason) for reason in STALLS)
    done = subprocess.run(
        [str(ncu()), "--csv", *sections, "--metrics", stalls, *command],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    check_counters(done.stdout + done.stderr)
    lines = done.stdout.splitlines()
    try:
        header = next(index for index, line in enumerate(lines) if line.startswith('"ID"'))
    except StopIteration:
        said = done.stdout[-400:] + done.stderr[-400:]
        raise RuntimeError(f"Nsight Compute profiled no kernel of {command}: {said}") from None
    launches: dict[str, tuple[str, dict[str, float]]] = {}
    for row in csv.DictReader(lines[header:]):
        _, metrics = launches.setdefault(row["ID"], (row["Kernel Name"], {}))
        try:
            metrics[row["Metric Name"]] = float(row["Metric Value"].replace(",", ""))
        except ValueError:
            continue  # a metric with no number, such as a name
    return tuple(KernelCounters(kernel=kernel, metrics=metrics) for kernel, metrics in launches.values())
