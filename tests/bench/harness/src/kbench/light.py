"""A row's share of speed of light: how much of what its device can do the row's time used.

The share is the larger of the row's memory bandwidth over the device's and its FLOP rate over the device's rate for the
row's dtype, at the clock the row recorded. A share past `LIMIT` cannot be, and the row's status becomes `impossible`,
which no ranking counts: the work was not done (a skipped computation, an answer returned from a cache) or the
folder's `[work]` counts more than the device moves or computes. The memory share always decides; the compute share
decides only where the folder's operation count is a lower bound for every correct algorithm, which `[work] direct`
withholds for a folder whose fastest route may do fewer operations than the direct count (a convolution by Winograd or
an FFT). The module holds no device facts: a host gives the peaks, as numbers."""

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
    """A row's share of speed of light, the larger of its `memory` and `compute` shares (None where the row has no such
    work), `bound` naming the one that sets it, the peaks it divides by (`gb_s`, and `tflop_s` at the row's clock) and
    `source` of the peak of the bound. A `direct` row's `[work]` counts the operations of the direct algorithm, which a
    faster one (Winograd, FFT) may beat, so only its memory share can make it impossible."""

    share: float
    bound: str
    memory: float | None
    compute: float | None
    direct: bool
    gb_s: float | None
    tflop_s: float | None
    source: str | None

    @property
    def impossible(self) -> bool:
        compute = None if self.direct else self.compute
        return any(share > LIMIT for share in (self.memory, compute) if share is not None)


def light(
    peak: Peak,
    *,
    bytes_moved: float,
    flop: float,
    cold_ns: float,
    steady_ns: float | None,
    dtype: str,
    clock_mhz: float | None,
    direct: bool,
) -> Light | None:
    """The share of speed of light of a row, None where the row has no work or the peak no rate to divide it by.

    The memory share reads the cold time, the call after a flush, since a warm repeat of a call that fits the last
    cache level moves its bytes faster than the memory can. The compute share reads the faster of that and the steady
    time (`steady_ns`, None where the row has none), since no cache lifts a rate of the arithmetic pipes. `direct` is
    the folder's `[work] direct`."""
    if cold_ns <= 0:
        return None
    rate = peak.rate(dtype, clock_mhz)
    memory = bytes_moved / cold_ns / peak.gb_s if peak.gb_s is not None and bytes_moved > 0 else None
    compute = flop / min(cold_ns, steady_ns or cold_ns) / 1e3 / rate if rate is not None and flop > 0 else None
    shares = {bound: share for bound, share in (("memory", memory), ("compute", compute)) if share is not None}
    if not shares:
        return None
    bound = max(shares, key=shares.__getitem__)
    named = "memory" if bound == "memory" else dtype if dtype in peak.tflop_s else "other"
    return Light(
        share=shares[bound],
        bound=bound,
        memory=memory,
        compute=compute,
        direct=direct,
        gb_s=peak.gb_s,
        tflop_s=rate,
        source=peak.sources.get(named),
    )


def verdict(status: str, found: Light | None) -> str:
    """`status`, or `impossible` for a row that ran and measured something and whose share is past the limit."""
    return IMPOSSIBLE if status in RANKED and found is not None and found.impossible else status
