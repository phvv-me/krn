"""krn's long-line softmax against variants of its one-launch kernel: the least device time of 20 calls (CUPTI kernel
records, each call's kernels summed), the most registers a thread, and the largest error relative to NumPy's float64
softmax.

- `library`: `la.softmax`, as the leaderboard calls it.
- `line1`: the library's `line_block` in one launch a row (tiles of 8,192 in its write).
- `stepped`: the same first pass (an online maximum and sum, two exps an element) with a write in tiles of 2,048.
- `tiled`: a first pass in tiles of 2,048 (one exp an element) and the same write.
- `inverted`: `tiled` with each exponential times the sum's reciprocal.
- `whole` and `whole-inverse`: the row as one tile of 16,384, read once.
- `narrow` and `narrow-inverse`: the row as one tile of 10,240, for rows of at most that.
- `whole-exact` and `narrow-exact`: each quotient from the sum's reciprocal, corrected by two fused multiply-adds
  (Markstein), which gives the correctly rounded quotient for every normal one.

argv: ROWSxCOLS shapes, each with an optional `:bf16`."""

import logging
import sys
from collections.abc import Callable

import ml_dtypes
import numpy as np

import krn
from krn import Blocks, Matrix, block, kernel, la, math
from krn import types as T
from krn.la.lines.chunks import line_block
from krn.la.lines.constants import AT_HIGHEST, EXP
from krn.la.lines.partials import Plan, allocate, center_parts, chunk_peaks, highest
from krn.la.lines.softmax import Softmax
from krn.profile.providers.nv.bindings import cupti
from krn.runtime.host import Device

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("probe")
launches: list[tuple[str, int, int]] = []
STEP = 2048
WIDTH = 16384
NARROW = 10240
LANES = 512


def requested() -> tuple[int, int]:
    return 8 * 1024 * 1024, 0


def completed(activities) -> None:
    launches.extend(
        (a.name, a.end - a.start, a.registers_per_thread)
        for a in activities
        if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL
    )


@kernel
def step_write(x, parts, y, plan):
    """The library's write in tiles of STEP, its divisor from the partials."""
    line = block.index().x
    anchor, offset = center_parts(parts, line, plan)
    divisor = Softmax().chunks(parts, line, anchor + offset, plan)
    for start in range(0, plan.chunk, STEP):
        y[line, start : start + STEP] = math.exp(x[line, start : start + STEP].to(T.f32) - anchor - offset) / divisor


@kernel
def tile_peaks(x, parts, plan):
    """The line's largest value and sum of exponentials, a tile of STEP at a time."""
    line = block.index().x
    top, total = -math.inf, 0.0
    for start in range(0, plan.chunk, STEP):
        values = x[line, start : start + STEP].to(T.f32).pad[0, 0](-math.inf)
        new = max(top, values.max())
        total = total * math.exp(top - new) + math.exp(values - new).sum()
        top = new
    if block.thread_rank() == 0:
        parts[line, 0] = total
        parts[line, 2] = top


@kernel
def inverse_write(x, parts, y, plan):
    """The write in tiles of STEP, each exponential times the sum's reciprocal."""
    line = block.index().x
    offset = highest(parts, line, plan)
    inverse = 1.0 / Softmax().chunks(parts, line, offset, plan)
    for start in range(0, plan.chunk, STEP):
        y[line, start : start + STEP] = math.exp(x[line, start : start + STEP].to(T.f32) - offset) * inverse


@kernel
def stepped[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], y: Matrix[E], plan: Plan) -> None:
    chunk_peaks(x, parts, plan)
    block.sync()
    step_write(x, parts, y, plan)


@kernel
def tiled[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], y: Matrix[E], plan: Plan) -> None:
    tile_peaks(x, parts, plan)
    block.sync()
    step_write(x, parts, y, plan)


@kernel
def inverted[E: T.fp](x: Matrix[E], parts: Matrix[T.f32], y: Matrix[E], plan: Plan) -> None:
    tile_peaks(x, parts, plan)
    block.sync()
    inverse_write(x, parts, y, plan)


@kernel
def whole[E: T.fp](x: Matrix[E], y: Matrix[E]) -> None:
    line = block.index().x
    values = x[line, 0:WIDTH].to(T.f32).pad[0, 0](-math.inf)
    weights = math.exp(values - values.max())
    y[line, 0:WIDTH] = weights / weights.sum()


@kernel
def whole_inverse[E: T.fp](x: Matrix[E], y: Matrix[E]) -> None:
    line = block.index().x
    values = x[line, 0:WIDTH].to(T.f32).pad[0, 0](-math.inf)
    weights = math.exp(values - values.max())
    y[line, 0:WIDTH] = weights * (1.0 / weights.sum())


@kernel
def whole_exact[E: T.fp](x: Matrix[E], y: Matrix[E]) -> None:
    line = block.index().x
    values = x[line, 0:WIDTH].to(T.f32).pad[0, 0](-math.inf)
    weights = math.exp(values - values.max())
    total = weights.sum()
    inverse = 1.0 / total
    first = weights * inverse
    y[line, 0:WIDTH] = math.fma(math.fma(first, -total, weights), inverse, first)


@kernel
def narrow[E: T.fp](x: Matrix[E], y: Matrix[E]) -> None:
    line = block.index().x
    values = x[line, 0:NARROW].to(T.f32).pad[0, 0](-math.inf)
    weights = math.exp(values - values.max())
    y[line, 0:NARROW] = weights / weights.sum()


@kernel
def narrow_inverse[E: T.fp](x: Matrix[E], y: Matrix[E]) -> None:
    line = block.index().x
    values = x[line, 0:NARROW].to(T.f32).pad[0, 0](-math.inf)
    weights = math.exp(values - values.max())
    y[line, 0:NARROW] = weights * (1.0 / weights.sum())


@kernel
def narrow_exact[E: T.fp](x: Matrix[E], y: Matrix[E]) -> None:
    line = block.index().x
    values = x[line, 0:NARROW].to(T.f32).pad[0, 0](-math.inf)
    weights = math.exp(values - values.max())
    total = weights.sum()
    inverse = 1.0 / total
    first = weights * inverse
    y[line, 0:NARROW] = math.fma(math.fma(first, -total, weights), inverse, first)


def plan_of(cols: int, step: int) -> Plan:
    """One block a row, its chunk the row rounded up to tiles of `step`."""
    return Plan(
        chunk=-(-cols // step) * step,
        pieces=1,
        lanes=LANES,
        length=T.f32(cols),
        write=EXP,
        center=AT_HIGHEST,
        moments=False,
        peaks=True,
        magnitudes=False,
    )


class Case:
    """One shape and type: the input, its exact softmax, and the partials, plans and launch every variant shares."""

    def __init__(self, x: krn.Tensor, label: str) -> None:
        rows, self.cols = x.shape
        held = x.numpy().astype(np.float64)
        weights = np.exp(held - held.max(axis=1, keepdims=True))
        self.x, self.label, self.exact = x, label, weights / weights.sum(axis=1, keepdims=True)
        self.parts = allocate(x, rows, 1)
        self.launch = Blocks(rows, 1, threads=LANES)
        self.plan, self.library_plan = plan_of(self.cols, STEP), plan_of(self.cols, 8192)

    def _least(self, name: str, y: krn.Tensor) -> tuple[float, int]:
        """The least time of a call in microseconds, each of its kernels at its least, and the most registers."""
        cupti.activity_flush_all(1)
        launches.clear()
        for _ in range(20):
            VARIANTS[name](self, y)
        y.numpy()
        cupti.activity_flush_all(1)
        least: dict[str, int] = {}
        for kernel_name, ns, _ in launches:
            least[kernel_name] = min(ns, least.get(kernel_name, ns))
        return sum(least.values()) / 1e3, max(count for _, _, count in launches)

    def timed(self, name: str) -> None:
        """Log the variant's least time a call over 20 calls, its registers and its error."""
        y = krn.zeros(self.x.shape, dtype=self.x.dtype, device=self.x.device)
        out = VARIANTS[name](self, y)
        result = (y if out is None else out).numpy().astype(np.float64)
        error = float((np.abs(result - self.exact) / self.exact).max())
        least, registers = self._least(name, y)
        log.info("%s %s: %.1f us least, %d registers, relative error %.2e", self.label, name, least, registers, error)


def case_of(spec: str, rng: np.random.Generator, device: Device) -> Case:
    """The case `ROWSxCOLS[:bf16]`, its values uniform in [0, 1)."""
    shape_text, _, kind = spec.partition(":")
    rows, cols = map(int, shape_text.split("x"))
    values = rng.uniform(0.0, 1.0, (rows, cols)).astype(np.float32)
    x = krn.tensor(values.astype(ml_dtypes.bfloat16) if kind == "bf16" else values, device=device)
    return Case(x, f"{shape_text} {kind or 'f32'}")


VARIANTS: dict[str, Callable[[Case, krn.Tensor], krn.Tensor | None]] = {
    "library": lambda case, y: la.softmax(case.x),
    "line1": lambda case, y: line_block(case.x, case.parts, y, Softmax(), case.library_plan, launch=case.launch),
    "stepped": lambda case, y: stepped(case.x, case.parts, y, case.plan, launch=case.launch),
    "tiled": lambda case, y: tiled(case.x, case.parts, y, case.plan, launch=case.launch),
    "inverted": lambda case, y: inverted(case.x, case.parts, y, case.plan, launch=case.launch),
    "whole": lambda case, y: whole(case.x, y, launch=case.launch),
    "whole-inverse": lambda case, y: whole_inverse(case.x, y, launch=case.launch),
    "whole-exact": lambda case, y: whole_exact(case.x, y, launch=case.launch),
    "narrow": lambda case, y: narrow(case.x, y, launch=case.launch),
    "narrow-inverse": lambda case, y: narrow_inverse(case.x, y, launch=case.launch),
    "narrow-exact": lambda case, y: narrow_exact(case.x, y, launch=case.launch),
}

cupti.activity_register_callbacks(requested, completed)
cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)
krn.configure(**{"cache.disk": False})
gpu = next(each for each in krn.devices() if each.kind == "gpu")
generator = np.random.default_rng(7)
for spec in sys.argv[1:]:
    case = case_of(spec, generator, gpu)
    for variant in VARIANTS:
        if not (variant.startswith("narrow") and case.cols > NARROW):
            case.timed(variant)
