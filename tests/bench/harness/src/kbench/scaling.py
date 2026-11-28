"""How one version scales over the rungs of a ladder session (`--bench-ladder`). The rate of a call climbs with its
size, so one straight line `ns = alpha + work / rate` misses the measured curve: by 30 to 60 percent at some sizes on
the M4 Pro, 2026-11-14, for krn and torch alike. A ladder therefore reads three numbers from its rungs: the floor, the
time of its smallest rung; the asymptotic rate, the highest rate a whole call reached on any rung; and the half-rate
work, the work at which a whole call first reaches half of that asymptote. The asymptote is a rate that was measured,
never one extrapolated: the rate of the work one rung adds over the one before overstates it whenever a smaller rung
ran slow (6.5 TFLOP/s against 4.3 measured for krn's matmul on the M4 Pro, whose rungs do not ascend in time). The line
is fitted too, with its worst relative miss beside it, and is never the only number."""

import logging
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import cached_property
from itertools import pairwise

from ._values import value
from .common import MIN_RUNGS, RUNG
from .records import Row, ScalingRow

LINE_ERROR = 0.15  # a line that misses a rung by more than this describes no version, and its row says so
_TERA_PER_NS = 1e-3  # FLOP per nanosecond to TFLOP per second
_NS_PER_MS = 1e6
log = logging.getLogger(__name__)


@value
class Rung:
    """One size of a ladder: its work, and the median time of one call at that size."""

    work: float
    ns: float

    @property
    def rate(self) -> float:
        return self.work / self.ns


@value
class Line:
    """The line `ns = alpha_ns + slope_ns * work` through the rungs of a ladder, fitted by least squares on the relative
    miss of each rung, so a small size counts as a large one does. `error` is the largest relative miss."""

    alpha_ns: float
    slope_ns: float
    error: float

    @classmethod
    def through(cls, rungs: Sequence[Rung]) -> Line:
        """The line fitted through the rungs of a ladder.

        With u = 1 / ns and v = work / ns of each rung, it is the alpha and slope that bring alpha * u + slope * v
        nearest to one over the rungs."""
        points = [(1 / rung.ns, rung.rate) for rung in rungs]
        inverse_sum, rate_sum = (math.fsum(column) for column in zip(*points, strict=True))
        inverse_square = math.fsum(inverse * inverse for inverse, _ in points)
        rate_square = math.fsum(rate * rate for _, rate in points)
        cross = math.fsum(inverse * rate for inverse, rate in points)
        determinant = inverse_square * rate_square - cross * cross
        alpha = (inverse_sum * rate_square - rate_sum * cross) / determinant
        slope = (rate_sum * inverse_square - inverse_sum * cross) / determinant
        error = max(abs(alpha * inverse + slope * rate - 1) for inverse, rate in points)
        return cls(alpha_ns=alpha, slope_ns=slope, error=error)

    @property
    def fits(self) -> bool:
        return self.error <= LINE_ERROR

    @property
    def rate(self) -> float | None:
        """The rate the line's slope states, or None for a slope that is not positive."""
        return 1 / self.slope_ns if self.slope_ns > 0 else None


@value
class Ladder:
    """The timed rungs of one version on one device, by ascending work."""

    rungs: tuple[Rung, ...]

    def __post_init__(self) -> None:
        if len(self.rungs) < MIN_RUNGS:
            raise ValueError(f"a ladder needs {MIN_RUNGS} timed rungs, not {len(self.rungs)}")
        if any(below.work >= above.work for below, above in pairwise(self.rungs)):
            raise ValueError("the rungs of a ladder ascend in work")

    @property
    def floor(self) -> Rung:
        return self.rungs[0]

    @cached_property
    def half_work(self) -> float | None:
        """The work at which the rate of a whole call first reaches half of the asymptote.

        It is interpolated between the two rungs around it on logarithmic axes, and None when the smallest rung
        already runs at half the asymptote, so the ladder starts above that point."""
        if self.floor.rate >= (half := self.rate / 2):
            return None
        below, above = next((low, high) for low, high in pairwise(self.rungs) if low.rate < half <= high.rate)
        share = math.log(half / below.rate) / math.log(above.rate / below.rate)
        return below.work * (above.work / below.work) ** share

    @cached_property
    def line(self) -> Line:
        return Line.through(self.rungs)

    @cached_property
    def rate(self) -> float:
        """The asymptotic rate: the highest rate a whole call reached on any rung."""
        return max(rung.rate for rung in self.rungs)


def summaries(rows: Sequence[Row]) -> list[ScalingRow]:
    """One scaling row per version, device and ladder of a session that timed MIN_RUNGS rungs or more."""
    found: defaultdict[tuple[str, str, int | None, str, str], list[Row]] = defaultdict(list)
    for row in rows:
        if RUNG in row.size_class and row.median_ns is not None:
            found[row.example, row.language, row.device_index, row.device, row.size_class.partition(RUNG)[0]].append(
                row
            )
    return [_summary(top, timed) for (*_, top), timed in found.items() if len(timed) >= MIN_RUNGS]


def _summary(top: str, timed: Sequence[Row]) -> ScalingRow:
    """The scaling row of one ladder.

    It holds the three numbers over the operations and over the bytes of each rung, and the line over the
    operations."""
    ops, traffic = _ladder(timed, lambda row: row.flop), _ladder(timed, lambda row: row.bytes)
    last = max(timed, key=lambda row: row.flop)
    summary = ScalingRow(
        arch=last.arch,
        device=last.device,
        device_index=last.device_index,
        example=last.example,
        floor_bytes=traffic.floor.work,
        floor_flop=ops.floor.work,
        floor_ns=ops.floor.ns,
        half_bytes=traffic.half_work,
        half_flop=ops.half_work,
        kind=last.kind,
        language=last.language,
        line_alpha_ns=ops.line.alpha_ns,
        line_error=ops.line.error,
        line_fits=ops.line.fits,
        line_tflop_s=None if ops.line.rate is None else ops.line.rate * _TERA_PER_NS,
        machine=last.machine,
        measured_at=datetime.now(UTC).isoformat(timespec="seconds"),
        ran_on=last.ran_on,
        rate_gb_s=traffic.rate,
        rate_tflop_s=ops.rate * _TERA_PER_NS,
        rungs=len(timed),
        rungs_rejected=sum(bool(row.rejected) for row in timed),
        size_class=top,
        source_sha256=last.source_sha256,
        vendor=last.vendor,
    )
    log.info(
        "%s %s on %s: floor %.3g ms, asymptote %.3g TFLOP/s and %.3g GB/s, half-rate work %s, line miss %.0f%%",
        summary.example,
        summary.language,
        summary.device,
        summary.floor_ns / _NS_PER_MS,
        summary.rate_tflop_s,
        summary.rate_gb_s,
        "below the ladder" if summary.half_flop is None else f"{summary.half_flop:.3g} FLOP",
        100 * summary.line_error,
    )
    return summary


def _ladder(timed: Sequence[Row], work: Callable[[Row], float]) -> Ladder:
    """The ladder of the timed rows over one measure of their work."""
    rungs = [Rung(work=work(row), ns=row.median_ns) for row in timed if row.median_ns is not None]
    return Ladder(rungs=tuple(sorted(rungs, key=lambda rung: rung.work)))
