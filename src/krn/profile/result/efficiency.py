import math
from collections import defaultdict
from statistics import median
from typing import TYPE_CHECKING

from rich.table import Table

from ..._internals.dataclass import value

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import JustifyMethod

    from ..trace import KernelTrace

_NS_PER_MS = 1_000_000


def _grid_blocks(shape: str) -> int:
    """The total extent of a launch shape, 0 when it has no digits."""
    cleaned = shape.replace("(", " ").replace(")", " ").replace(",", " ").replace("x", " ")
    digits = [int(part) for part in cleaned.split() if part.isdigit()]
    return math.prod(digits) if digits else 0


@value
class KernelEfficiency:
    """Launch shape and efficiency for one kernel name, aggregated over its calls."""

    name: str
    calls: int
    total_ms: float
    best_ms: float
    wait_ms: float | None
    shared_bytes: int
    blocks: int
    block_threads: int
    registers: int
    resident_blocks: int | None
    waves: float | None
    tail_waste_pct: float | None

    @classmethod
    def aggregate(cls, kernels: Sequence[KernelTrace], sm_count: int | None) -> list[KernelEfficiency]:
        """Rank kernels that ran by total device time, each with its launch shape. A kernel's waves count its blocks
        over the blocks the machine holds at once, its multiprocessors times the resident blocks the driver gave for
        its launch; a kernel krn did not launch (a vendor library's) has no resident count, so its waves are
        unknown."""
        groups: defaultdict[str, list[KernelTrace]] = defaultdict(list)
        for kernel in kernels:
            if kernel.end_ns > kernel.start_ns:
                groups[kernel.name].append(kernel)

        rows: list[KernelEfficiency] = []
        for name, traces in groups.items():
            blocks = max(_grid_blocks(t.grid) for t in traces)
            resident = traces[0].resident_blocks
            slots = None if sm_count is None or not resident else sm_count * resident
            waves = blocks / slots if slots else None
            whole = 0 if waves is None else int(waves)
            partial = 0 if waves is None else waves - whole
            waits = [wait for t in traces if (wait := t.wait_ns) is not None]
            rows.append(
                cls(
                    name=name,
                    calls=len(traces),
                    total_ms=sum(t.end_ns - t.start_ns for t in traces) / _NS_PER_MS,
                    best_ms=min(t.duration_ns for t in traces) / _NS_PER_MS,
                    wait_ms=median(waits) / _NS_PER_MS if waits else None,
                    shared_bytes=traces[0].static_shared_mem,
                    blocks=blocks,
                    block_threads=_grid_blocks(traces[0].block),
                    registers=traces[0].registers,
                    resident_blocks=resident,
                    waves=waves,
                    tail_waste_pct=None
                    if waves is None
                    else (0.0 if partial == 0 else (1 - partial) / (whole + 1) * 100),
                )
            )
        return sorted(rows, key=lambda r: r.total_ms, reverse=True)


@value
class EfficiencyReport:
    """Launch efficiency across every kernel observed, with achieved bandwidth."""

    rows: tuple[KernelEfficiency, ...] = ()
    sm_count: int | None = None
    peak_bandwidth_gbs: float | None = None
    bytes_moved: int | None = None
    measured_ns: int | None = None

    @classmethod
    def build(
        cls,
        kernels: Sequence[KernelTrace],
        *,
        sm_count: int | None,
        peak_bandwidth_gbs: float | None = None,
        bytes_moved: int | None = None,
        measured_ns: int | None = None,
        top: int = 12,
    ) -> EfficiencyReport:
        rows = KernelEfficiency.aggregate(kernels, sm_count)
        return cls(
            rows=tuple(rows[:top]),
            sm_count=sm_count,
            peak_bandwidth_gbs=peak_bandwidth_gbs,
            bytes_moved=bytes_moved,
            measured_ns=sum(k.duration_ns for k in kernels if k.duration_ns > 0)
            if measured_ns is None
            else measured_ns,
        )

    @property
    def achieved_gbs(self) -> float | None:
        """Payload bytes over total device time."""
        nanos = self.measured_ns if self.measured_ns is not None else int(self.total_ms * 1e6)
        if nanos <= 0 or self.bytes_moved is None:
            return None
        return self.bytes_moved / nanos

    @property
    def bandwidth_utilisation_pct(self) -> float | None:
        achieved = self.achieved_gbs
        if not self.peak_bandwidth_gbs or achieved is None:
            return None
        return 100.0 * achieved / self.peak_bandwidth_gbs

    @property
    def total_ms(self) -> float:
        return self.measured_ns / 1e6 if self.measured_ns is not None else sum(row.total_ms for row in self.rows)

    @staticmethod
    def _readable(name: str) -> str:
        """A kernel name with the Itanium mangling and JIT suffix trimmed to its first three parts."""
        if not name.startswith("_ZN"):
            return name
        parts: list[str] = []
        index = 3
        while index < len(name) and name[index].isdigit():
            end = index
            while end < len(name) and name[end].isdigit():
                end += 1
            length = int(name[index:end])
            index = end + length
            parts.append(name[end:index])
        return ".".join(parts[:3]) if parts else name

    def __rich__(self) -> Table:
        title = f"launch efficiency ({self.sm_count if self.sm_count is not None else '?'} compute units"
        if (achieved := self.achieved_gbs) is not None:
            title += f", {achieved:.0f} GB/s achieved"
        if (utilisation := self.bandwidth_utilisation_pct) is not None:
            title += f" = {utilisation:.1f}% of peak"
        table = Table(title=title + ")", title_style="bold")
        columns: tuple[tuple[str, JustifyMethod], ...] = (
            ("kernel", "left"),
            ("calls", "right"),
            ("total ms", "right"),
            ("best ms", "right"),
            ("wait ms", "right"),
            ("blocks", "right"),
            ("thr/blk", "right"),
            ("shared B", "right"),
            ("blk/SM", "right"),
            ("waves", "right"),
            ("tail %", "right"),
        )
        for column, justify in columns:
            table.add_column(column, justify=justify)
        for row in self.rows:
            table.add_row(
                EfficiencyReport._readable(row.name)[:40],
                f"{row.calls}",
                f"{row.total_ms:.2f}",
                f"{row.best_ms:.3f}",
                "?" if row.wait_ms is None else f"{row.wait_ms:.3f}",
                f"{row.blocks}",
                f"{row.block_threads}",
                f"{row.shared_bytes}",
                "?" if row.resident_blocks is None else f"{row.resident_blocks}",
                "?" if row.waves is None else f"{row.waves:.2f}",
                "?" if row.tail_waste_pct is None else f"{row.tail_waste_pct:.1f}",
            )
        return table
