import pytest
from hypothesis import given
from hypothesis import strategies as st

from kbench.light import IMPOSSIBLE, LIMIT, Light, Peak, light, verdict

DTYPES = ("float32", "float16", "float8_e4m3fn")
STATUSES = ("correct", "loose", "timed")
rates = st.floats(min_value=1e-2, max_value=1e4)
times = st.floats(min_value=1.0, max_value=1e9)
fractions = st.floats(min_value=1e-3, max_value=100)
clocks = st.floats(min_value=100, max_value=4000)
dtypes = st.sampled_from((*DTYPES, "uint16"))
peaks = st.builds(
    Peak,
    gb_s=rates,
    tflop_s=st.fixed_dictionaries({dtype: rates for dtype in DTYPES}),
    other_tflop_s=rates,
    clock_mhz=clocks,
    sources=st.just({"memory": "table", "float32": "measured", "other": "library"}),
)


def bytes_at(peak: Peak, fraction: float, ns: float) -> float:
    """The bytes a row moves in `ns` at `fraction` of the peak bandwidth."""
    assert peak.gb_s is not None
    return fraction * peak.gb_s * ns


def flop_at(peak: Peak, dtype: str, fraction: float, ns: float) -> float:
    """The operations a row of `dtype` does in `ns` at `fraction` of the peak rate."""
    rate = peak.tflop_s.get(dtype, peak.other_tflop_s)
    assert rate is not None
    return fraction * rate * 1e3 * ns


def judged(
    peak: Peak,
    ns: float,
    *,
    moved: float = 0.0,
    flop: float = 0.0,
    steady: float | None = None,
    dtype: str = "float32",
    clock: float | None = None,
    direct: bool = False,
) -> Light:
    found = light(
        peak, bytes_moved=moved, flop=flop, cold_ns=ns, steady_ns=steady, dtype=dtype, clock_mhz=clock, direct=direct
    )
    assert found is not None
    return found


@given(peaks, fractions, times)
def test_a_row_at_a_fraction_of_the_bandwidth_has_that_share(peak, fraction, ns):
    found = judged(peak, ns, moved=bytes_at(peak, fraction, ns))
    assert found.share == pytest.approx(fraction, rel=1e-9)
    assert (found.bound, found.gb_s, found.source) == ("memory", peak.gb_s, "table")


@given(peaks, dtypes, fractions, times)
def test_a_row_at_a_fraction_of_the_rate_of_its_dtype_has_that_share(peak, dtype, fraction, ns):
    found = judged(peak, ns, flop=flop_at(peak, dtype, fraction, ns), dtype=dtype)
    assert found.share == pytest.approx(fraction, rel=1e-9)
    assert found.bound == "compute"
    assert found.source == peak.sources.get(dtype if dtype in DTYPES else "other")


@given(peaks, dtypes, fractions, times, fractions)
def test_the_share_is_the_larger_of_the_two_and_doubles_when_the_time_halves(peak, dtype, traffic, ns, arithmetic):
    moved, flop = bytes_at(peak, traffic, ns), flop_at(peak, dtype, arithmetic, ns)
    assert judged(peak, ns, moved=moved, flop=flop, dtype=dtype).share == pytest.approx(
        max(traffic, arithmetic), rel=1e-9
    )
    halved = judged(peak, ns / 2, moved=moved, flop=flop, dtype=dtype)
    assert halved.share == pytest.approx(2 * max(traffic, arithmetic), rel=1e-9)


@given(peaks, dtypes, fractions, times, clocks)
def test_a_lower_clock_raises_the_compute_share_and_leaves_the_memory_share(peak, dtype, fraction, ns, clock):
    assert peak.clock_mhz is not None
    arithmetic = judged(peak, ns, flop=flop_at(peak, dtype, fraction, ns), dtype=dtype, clock=clock)
    assert arithmetic.share == pytest.approx(fraction * peak.clock_mhz / clock, rel=1e-9)
    traffic = judged(peak, ns, moved=bytes_at(peak, fraction, ns), dtype=dtype, clock=clock)
    assert traffic.share == pytest.approx(fraction, rel=1e-9)


@given(peaks, dtypes, fractions, times)
def test_the_steady_time_lowers_the_compute_share_only(peak, dtype, fraction, ns):
    arithmetic = judged(peak, ns, flop=flop_at(peak, dtype, fraction, ns), steady=ns / 4, dtype=dtype)
    assert arithmetic.share == pytest.approx(4 * fraction, rel=1e-9)
    traffic = judged(peak, ns, moved=bytes_at(peak, fraction, ns), steady=ns / 4, dtype=dtype)
    assert traffic.share == pytest.approx(fraction, rel=1e-9)


@given(peaks, times)
def test_a_row_is_impossible_past_the_limit_and_only_if_it_ran(peak, ns):
    below = judged(peak, ns, moved=bytes_at(peak, LIMIT - 0.001, ns))
    above = judged(peak, ns, moved=bytes_at(peak, LIMIT + 0.001, ns))
    assert [verdict(status, below) for status in STATUSES] == list(STATUSES)
    assert [verdict(status, above) for status in STATUSES] == [IMPOSSIBLE] * 3
    unran = ("failed", "timeout", "unsupported", "skipped", "empty")
    assert [verdict(status, above) for status in unran] == list(unran)
    assert verdict("correct", None) == "correct"


@given(peaks, dtypes, times, st.floats(min_value=LIMIT + 0.001, max_value=100), st.sampled_from(STATUSES))
def test_a_direct_row_is_impossible_by_its_memory_share_alone(peak, dtype, ns, fraction, status):
    arithmetic = judged(peak, ns, flop=flop_at(peak, dtype, fraction, ns), dtype=dtype, direct=True)
    assert arithmetic.share == pytest.approx(fraction, rel=1e-9)
    assert (arithmetic.bound, arithmetic.impossible, verdict(status, arithmetic)) == ("compute", False, status)
    moved, flop = bytes_at(peak, fraction, ns), flop_at(peak, dtype, 1.0, ns)
    traffic = judged(peak, ns, moved=moved, flop=flop, dtype=dtype, direct=True)
    assert (traffic.bound, traffic.impossible, verdict(status, traffic)) == ("memory", True, IMPOSSIBLE)
    strict = judged(peak, ns, flop=flop_at(peak, dtype, fraction, ns), dtype=dtype)
    assert (strict.share, strict.impossible) == (arithmetic.share, True)


KNOWN = Peak(gb_s=100.0, tflop_s={"float32": 10.0})


@pytest.mark.parametrize(
    ("peak", "moved", "flop", "ns"),
    [(KNOWN, 0, 0, 5.0), (Peak(), 1e9, 1e9, 5.0), (KNOWN, 1e9, 1e9, 0.0)],
    ids=["no work", "no peak", "no time"],
)
def test_a_row_with_no_work_or_no_peak_or_no_time_has_no_share(peak, moved, flop, ns):
    found = light(
        peak, bytes_moved=moved, flop=flop, cold_ns=ns, steady_ns=None, dtype="float32", clock_mhz=None, direct=False
    )
    assert found is None


def test_a_dtype_with_no_rate_is_judged_on_its_memory_share_alone():
    unrated = judged(KNOWN, 5.0, moved=1e9, flop=1e9, dtype="uint8")
    assert (unrated.bound, unrated.tflop_s, unrated.compute) == ("memory", None, None)
