"""A krn device's speed of light for kbench's rows: the published peaks of `device.adapter.peak`, raised by what three
krn kernels sustain on the device itself, a stream copy, a read-only stream and a loop of matrix products.

`krn.hw.peaks` holds facts and cannot launch a kernel, so the kernels sit here, beside the timers that run them."""

import logging
import math
from collections.abc import Callable, Iterable, Mapping

from kbench.light import Peak

from ... import Matrix, T, Vector, block, empty, full, items, kernel, zeros
from ...errors import CaptureError
from ...hw.peaks import PeakRates, PeakSource
from ...runtime.api import Device
from ...types.numbers.floating import FloatingPoint, name_of
from .callee import InProcess
from .timers import Timer

log = logging.getLogger("krn.profile.bench.peaks")

ELEMENTS: Mapping[str, type[FloatingPoint]] = {"f32": T.f32, "f16": T.f16, "bf16": T.bf16}
TILES = ((64, 64, 16), (128, 128, 32))  # rows, columns and depth of one block's product
SIDE = 4096  # the output of the matrix loop, a side every tile divides, so a block count that fills any card
COPY_ELEMENTS = 2**28  # 1 GiB each way, far past any cache
VALUE = 0.5  # its square, 0.25, sums exactly in f32 over every round the loop makes, and 2**28 of it make 2**27
SUM_RTOL = 1e-3  # the read stream's f32 total against its closed form: a reduction that read too little is far off
BATCHES = 5
SECONDS = 0.02  # the least a timed call lasts
MAX_ROUNDS = 2**20

# The PeakRates keys a row's dtype can run at: the best rate among them is the row's peak, so a half type read as f32
# and a narrow type decoded to a wider one are never held to a rate their route could beat.
RUNS_AT: Mapping[str, tuple[str, ...]] = {
    "float64": ("f64",),
    "float32": ("f32", "tf32"),
    "float16": ("f16", "f32"),
    "bfloat16": ("bf16", "f32"),
    **dict.fromkeys(("float8_e4m3fn", "float8_e5m2", "mxfp8", "mxfp6"), ("fp8", "f16", "bf16", "f32")),
    **dict.fromkeys(("float4_e2m1fn", "mxfp4", "nvfp4"), ("fp4", "fp8", "f16", "bf16", "f32")),
    **dict.fromkeys(("int8", "uint8"), ("int8", "f32")),
}


@kernel
def stream_copy[E: T.fp](source: Vector[E], target: Vector[E]) -> None:
    for i in items(source):
        target[i] = source[i]


@kernel
def stream_read(source: Vector[T.f32], total: Vector[T.f32]) -> None:
    total[0] = source[:].sum()


@kernel
def matrix_loop[E: T.fp](a: Matrix[E], b: Matrix[E], out: Matrix[T.f32], rounds: T.i64, bm=64, bn=64, bk=16) -> None:
    """Each block adds `rounds` products of one `bm` by `bk` tile of `a` and one `bk` by `bn` tile of `b`, loaded once,
    so the matrix unit's rate is all it measures."""
    rows, cols = block.tile(bm, bn)
    left = a[rows, 0:bk]
    right = b[0:bk, cols]
    acc = zeros(bm, bn)
    for _ in range(rounds):
        acc += left @ right
    out[rows, cols] = acc


class Sustained:
    """What a krn device sustains: in decimal GB/s the larger of a copy of a large buffer (bytes read plus written) and
    a read-only stream over it, since most rows read more than they write, and for each element type the best matrix
    loop over `TILES` in GFLOP/s, each the least of `BATCHES` timed calls on the device's own timer. A loop the device
    refuses is left out, and a result a kernel did not compute raises."""

    def __init__(self, device: Device, timer: Timer) -> None:
        self._device = device
        self._timer = timer

    def rates(self) -> PeakRates:
        """The measured rates, with the source `measured`."""
        flops = {name: best for name, element in ELEMENTS.items() if (best := self._best_product(element)) is not None}
        return PeakRates(
            memory_bandwidth_gbs=self._memory(),
            memory_bandwidth_source=PeakSource.MEASURED,
            flops=flops,
            flops_sources=dict.fromkeys(flops, PeakSource.MEASURED),
        )

    def _seconds(self, call: Callable[[], None], calls: int, batches: int = BATCHES) -> float:
        """The least time of one call over `batches` batches of `calls` back-to-back calls, synchronized at each end."""
        callee = InProcess(call, self._timer)
        callee.batch(1)
        return min(callee.batch(calls) for _ in range(batches)) / calls / 1e9

    def _memory(self) -> float:
        source = full(COPY_ELEMENTS, VALUE, dtype=T.f32, device=self._device)
        target = empty(COPY_ELEMENTS, dtype=T.f32, device=self._device)
        total = empty(1, dtype=T.f32, device=self._device)
        copy_seconds = self._seconds(lambda: stream_copy(source, target), 8)
        read_seconds = self._seconds(lambda: stream_read(source, total), 8)
        if not (target.numpy() == VALUE).all():
            raise ValueError("the stream copy of the peak probe did not copy its buffer")
        if not math.isclose(float(total.numpy()[0]), VALUE * COPY_ELEMENTS, rel_tol=SUM_RTOL):
            raise ValueError("the read stream of the peak probe did not sum its buffer")
        copy = 2 * 4 * COPY_ELEMENTS / copy_seconds / 1e9
        read = 4 * COPY_ELEMENTS / read_seconds / 1e9
        log.info("%s: copy %.1f GB/s, read %.1f GB/s", self._device.adapter.name, copy, read)
        return max(copy, read)

    def _best_product(self, element: type[FloatingPoint]) -> float | None:
        return max((rate for tile in TILES if (rate := self._product(element, *tile)) is not None), default=None)

    def _product(self, element: type[FloatingPoint], bm: int, bn: int, bk: int) -> float | None:
        """GFLOP/s of the matrix loop at one tile, its rounds grown by 4 until a call lasts `SECONDS`, None where the
        device refuses it."""
        a = full((SIDE, bk), VALUE, dtype=element, device=self._device)
        b = full((bk, SIDE), VALUE, dtype=element, device=self._device)
        out = empty((SIDE, SIDE), dtype=T.f32, device=self._device)

        def launch(rounds: int) -> Callable[[], None]:
            return lambda: matrix_loop(a, b, out, rounds, bm=bm, bn=bn, bk=bk)

        rounds = 256
        try:
            while self._seconds(launch(rounds), 1, batches=1) < SECONDS and rounds < MAX_ROUNDS:
                rounds *= 4
            seconds = self._seconds(launch(rounds), 1)
        except CaptureError as refused:
            log.info(
                "%s: no %s matrix loop at %dx%dx%d: %s",
                self._device.adapter.name,
                name_of(element),
                bm,
                bn,
                bk,
                refused,
            )
            return None
        if not (out.numpy() == VALUE * VALUE * bk * rounds).all():
            raise ValueError("the matrix loop of the peak probe did not add every round")
        return 2 * bk * SIDE**2 * rounds / seconds / 1e9


def peak_of(rates: PeakRates) -> Peak:
    """kbench's peak from a device's rates: TFLOP/s for each dtype name a row carries, the best of the rates its route
    can use with that rate's source, and the f32 rate for a dtype `RUNS_AT` leaves out."""
    best = {dtype: found for dtype, keys in {**RUNS_AT, "other": ("f32",)}.items() if (found := _best(rates, keys))}
    sources = {name: source for name, (_, source) in best.items()}
    if rates.memory_bandwidth_source is not None:
        sources["memory"] = str(rates.memory_bandwidth_source)
    return Peak(
        gb_s=rates.memory_bandwidth_gbs,
        tflop_s={dtype: rate / 1e3 for dtype, (rate, _) in best.items() if dtype != "other"},
        other_tflop_s=best["other"][0] / 1e3 if "other" in best else None,
        clock_mhz=rates.clock_mhz,
        sources=sources,
    )


def _best(rates: PeakRates, keys: Iterable[str]) -> tuple[float, str] | None:
    """The largest FLOP rate among `keys` with its source, None where the device has none of them."""
    return max(((rates.flops[key], str(rates.flops_sources[key])) for key in keys if key in rates.flops), default=None)
