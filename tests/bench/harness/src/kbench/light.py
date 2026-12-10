"""A row's share of speed of light: how much of what its device can do the row's time used.

The share is the larger of the row's memory bandwidth over the device's and its FLOP rate over the device's rate for the
row's dtype, at the clock the row recorded. A share past `LIMIT` cannot be, and the row's status becomes `impossible`,
which no ranking counts: the work was not done (a skipped computation, an answer returned from a cache) or the
folder's `[work]` counts more than the device moves or computes. The module holds no device facts: a host gives the
peaks, as numbers."""

from collections.abc import Mapping
from dataclasses import field

from ._values import value

LIMIT = 1.05
IMPOSSIBLE = "impossible"
RANKED = frozenset({"correct", "loose", "timed"})  # the statuses of a row that ran and measured something


@value
class Peak:
    """What a device can at most do. `tflop_s` is the best rate each dtype name runs at, `other_tflop_s` the rate of a
    dtype that map leaves out, and `clock_mhz` the clock those FLOP rates hold at, which a row's clock scales them from.
    A quantity the host cannot give is None, and a row is judged on the other alone. `sources` says where each peak
    came from (`library`, `table` or `measured`), under `memory`, `other` and each dtype name."""

    gb_s: float | None = None
    tflop_s: Mapping[str, float] = field(default_factory=dict, hash=False)
    other_tflop_s: float | None = None
    clock_mhz: float | None = None
    sources: Mapping[str, str] = field(default_factory=dict, hash=False)

    def rate(self, dtype: str, clock_mhz: float | None) -> float | None:
        """The TFLOP/s of `dtype` at the clock a row recorded, the clock of the peak where it recorded none."""
        rate = self.tflop_s.get(dtype, self.other_tflop_s)
        if rate is None or clock_mhz is None or self.clock_mhz is None:
            return rate
        return rate * clock_mhz / self.clock_mhz


@value
class Light:
    """A row's share of speed of light, `bound` naming the quantity that sets it (`memory` or `compute`), the peaks it
    divides by (`gb_s`, and `tflop_s` at the row's clock) and `source` of the peak of the bound."""

    share: float
    bound: str
    gb_s: float | None
    tflop_s: float | None
    source: str | None

    @property
    def impossible(self) -> bool:
        return self.share > LIMIT


def light(
    peak: Peak,
    *,
    bytes_moved: float,
    flop: float,
    cold_ns: float,
    warm_ns: float | None,
    dtype: str,
    clock_mhz: float | None,
) -> Light | None:
    """The share of speed of light of a row, None where the row has no work or the peak no rate to divide it by.

    The memory share reads the cold time, the call after a flush, since a warm repeat of a call that fits the last
    cache level moves its bytes faster than the memory can. The compute share reads the faster of the two times, since
    no cache lifts a rate of the arithmetic pipes."""
    if cold_ns <= 0:
        return None
    rate = peak.rate(dtype, clock_mhz)
    shares = {}
    if peak.gb_s is not None and bytes_moved > 0:
        shares["memory"] = bytes_moved / cold_ns / peak.gb_s
    if rate is not None and flop > 0:
        shares["compute"] = flop / min(cold_ns, warm_ns or cold_ns) / 1e3 / rate
    if not shares:
        return None
    bound = max(shares, key=shares.__getitem__)
    named = "memory" if bound == "memory" else dtype if dtype in peak.tflop_s else "other"
    return Light(share=shares[bound], bound=bound, gb_s=peak.gb_s, tflop_s=rate, source=peak.sources.get(named))


def verdict(status: str, found: Light | None) -> str:
    """`status`, or `impossible` for a row that ran and measured something and whose share is past the limit."""
    return IMPOSSIBLE if status in RANKED and found is not None and found.impossible else status
