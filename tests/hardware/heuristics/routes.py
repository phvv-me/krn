"""Each body of each library function timed apart on every GPU of this machine: the rows `fit.py` fits the routes to.

`python routes.py <out.json> [function ...]`. A product is pinned through `la.matmul`; every other body is called by
itself, so no row depends on how a call chooses."""

import json
import logging
import platform
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
from time import perf_counter

import ml_dtypes
import numpy as np
from cell import Cell

import krn
from krn import Dispatch, Tensor, configure, la
from krn import types as T
from krn.compiler.dtypes import from_sketch
from krn.errors import TargetError
from krn.facts.targets import Apple, Dtype
from krn.ops.attention.call import attended
from krn.ops.candidates import Declined
from krn.ops.convolution import Conv
from krn.ops.convolution.call import Call, convolved
from krn.ops.general import General
from krn.ops.graph import Graph, executed
from krn.ops.graph_ir import Net
from krn.ops.held import Returned, held
from krn.ops.product.arguments import matmul_problem, read_types
from krn.ops.product.stacks import stacked
from krn.ops.product.work import product_work
from krn.ops.routes import Work
from krn.ops.tensor_reduce import along
from krn.ops.tensor_scan import scanned
from krn.runtime.host import Device

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("routes")

type Row = dict[str, str | float | list[int] | None]
type Argument = Tensor | Call | Net | str | int | bool

TYPES = {"f32": np.float32, "f16": np.float16, "bf16": ml_dtypes.bfloat16}
HALVES = ("f32", "f16")
GRAPH_TYPES = {"f32": T.f32, "f16": T.f16}
REFUSALS = (Declined, TargetError, NotImplementedError, MemoryError)
BATCH = 0.020
ROUNDS = 7
WARM = 0.08
MOST = 4096
QUEUED = 1 << 30
FUNCTIONS = ("executed", "matmul", "stacked", "scanned", "along", "convolved", "attended")
HELD = ("along", "attended", "convolved", "stacked")
PRODUCTS = (
    *((side, side, side) for side in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)),
    (1024, 1, 1024),
    (4096, 1, 4096),
    (1, 1024, 1024),
    (16, 16, 4096),
    (256, 256, 4096),
    (4096, 4096, 16),
    (2048, 2048, 64),
    (64, 4096, 64),
    (4096, 64, 64),
)
STACKS = (
    (4096, 4, 4, 4),
    (1024, 16, 16, 16),
    (16, 32, 32, 32),
    (256, 64, 64, 64),
    (64, 128, 128, 128),
    (16, 256, 256, 256),
    (4, 512, 512, 512),
    (1, 1024, 1024, 1024),
    (1024, 1, 1024, 1),
    (64, 16, 16, 1024),
)
SCANS = (
    ((1 << 10,), 0),
    ((1 << 16,), 0),
    ((1 << 20,), 0),
    ((1 << 24,), 0),
    ((100, 100), 1),
    ((1024, 1024), 1),
    ((10000, 100), 1),
    ((100, 10000), 1),
    ((16, 1 << 16), 1),
    ((4096, 4096), 1),
    ((100, 100), 0),
    ((1024, 1024), 0),
    ((4096, 256), 0),
    ((256, 4096), 0),
)
FOLDS = (
    ((1 << 22,), 0),
    ((100, 100), 1),
    ((1024, 1024), 1),
    ((16, 1 << 16), 1),
    ((1 << 16, 16), 1),
    ((4096, 4096), 1),
    ((100, 100), 0),
    ((1024, 1024), 0),
    ((4096, 256), 0),
    ((256, 4096), 0),
    ((64, 64, 64), 1),
    ((100, 100, 100), 1),
    ((8, 1024, 256), 1),
    ((8, 64, 1 << 16), 1),
    ((1000, 100, 1000), 1),
)
CONVOLUTIONS = (
    ((1, 3, 32, 32), (16, 3, 3, 3), {"padding": 1}),
    ((64, 3, 32, 32), (32, 3, 5, 5), {"padding": 2}),
    ((16, 64, 56, 56), (64, 64, 3, 3), {"padding": 1}),
    ((16, 64, 56, 56), (128, 64, 1, 1), {}),
    ((1, 16, 224, 224), (16, 16, 3, 3), {"padding": 1}),
    ((1, 256, 14, 14), (256, 256, 3, 3), {"padding": 1}),
    ((8, 32, 28, 28), (32, 1, 3, 3), {"padding": 1, "groups": 32}),
    ((16, 3, 224, 224), (64, 3, 7, 7), {"stride": 2, "padding": 3}),
)
LAYERS = (
    (1, 64, 64),
    (32, 128, 128),
    (64, 768, 768),
    (256, 1024, 1024),
    (512, 768, 3072),
    (2048, 2048, 2048),
    (8, 4096, 4096),
)
ATTENTIONS = (
    (1, 2, 10, 10, 64),
    (1, 2, 100, 100, 64),
    (1, 2, 300, 300, 64),
    (1, 2, 1000, 1000, 64),
    (1, 2, 4096, 4096, 64),
    (1, 2, 10000, 10000, 64),
    (1, 2, 1, 10, 64),
    (1, 2, 1, 100, 64),
    (1, 2, 1, 1000, 64),
    (1, 2, 1, 10000, 64),
    (1, 2, 1, 100000, 64),
    (1, 2, 1, 1000000, 64),
    (1, 1, 16, 16, 16),
    (32, 4, 64, 64, 32),
    (1, 8, 128, 128, 64),
    (8, 12, 197, 197, 64),
    (4, 8, 512, 512, 64),
    (1, 8, 1024, 1024, 64),
    (1, 1, 2048, 2048, 128),
    (1, 16, 100, 100, 128),
    (1, 16, 1000, 1000, 128),
    (1, 32, 2048, 2048, 64),
    (1, 16, 2048, 2048, 128),
    (1, 8, 4096, 4096, 64),
    (1, 4, 4096, 4096, 128),
    (1, 16, 4096, 4096, 128),
    (1, 4, 10000, 10000, 64),
    (1, 2, 10000, 10000, 128),
    (1, 8, 10000, 10000, 128),
    (4, 4, 300, 300, 256),
    (32, 32, 10, 10, 1024),
    (1, 1, 1, 256, 64),
    (1, 8, 1, 1024, 64),
    (4, 8, 1, 2048, 64),
    (1, 8, 1, 8192, 64),
)


def steady(run: Callable[[], None], wait: Callable[[], None], made: int) -> float:
    """The seconds a call of `run` takes in steady state.

    After `WARM` seconds of batches, `ROUNDS` rounds each time a batch of about `BATCH` seconds and one four times as
    long. The result is the fastest long batch minus the fastest short one over the extra calls, which leaves out the
    wait that ends each. `made` bytes a call bound a batch, and a call longer than a batch is timed alone.

    The warm time and the length of a batch are for the clock: an Apple GPU raises it over some 20 ms of work, and until
    then a call takes up to 2.5 times its steady time."""

    def timed(calls: int) -> float:
        start = perf_counter()
        for _ in range(calls):
            run()
        wait()
        return perf_counter() - start

    timed(1)
    timed(1)
    calls, most = 1, max(1, min(MOST, QUEUED // (4 * made) if made else MOST))
    while (took := timed(calls)) < BATCH and calls < most:
        calls = min(most, 2 * calls)
    if calls == 1:
        return min(took, *(timed(1) for _ in range(ROUNDS)))
    warmed = perf_counter() + WARM
    while perf_counter() < warmed:
        timed(calls)
    shorts, longs = zip(*((timed(calls), timed(4 * calls)) for _ in range(ROUNDS)), strict=True)
    short, long = min(shorts), min(longs)
    return (long - short) / (3 * calls) if long > short else long / (4 * calls)


class Sweep:
    """The rows of one device: each function's bodies timed on the same operands, with the call's `Work`."""

    def __init__(self, device: Device) -> None:
        self.device = device
        self.random = np.random.default_rng(0)

    def _bodies[**P, R: Returned](
        self, general: General[P, R], cell: Cell, args: Sequence[Argument], **named: Dtype | bool
    ) -> Iterator[Row]:
        """A row for the portable body and for each body whose condition holds on the device."""
        target = self.device.target
        bodies = {general.own: general.portable} | {
            general.labels[body]: body for condition, body in general.nodes if condition.matches(target)
        }
        for label, body in bodies.items():
            yield self._row(cell, label, partial(held(body) if cell.function in HELD else body, *args, **named))

    def _pinned(self, name: str, cell: Cell, a: Tensor, b: Tensor, out: Tensor) -> list[Row]:
        """The rows of a product as a call and as a plan, with `la.matmul` pinned to the body `name`."""
        with configure(dispatch=Dispatch(matmul=name)):
            return [
                self._row(cell, name, partial(la.matmul, a, b, out=out)),
                self._row(replace(cell, function="matmul_plan"), name, self._planned(a, b, out)),
            ]

    def _planned(self, a: Tensor, b: Tensor, out: Tensor) -> Callable[[], None]:
        """The plan of the product, made when it first runs so that a pin's refusal is the row's."""
        plans: list[Callable[[], Tensor]] = []

        def run() -> None:
            if not plans:
                plans.append(la.plan_matmul(a, b, out=out))
            plans[0]()

        return run

    def _row(self, cell: Cell, label: str, run: Callable[[], None]) -> Row:
        row: Row = {
            "machine": platform.node(),
            "device": self.device.name,
            "target": self.device.target.arch,
            "function": cell.function + cell.work.case,
            "label": label,
            "dtype": cell.kind,
            "shape": list(cell.shape),
            "least": cell.work.least(self.device.adapter, cell.kind),
            "idle": cell.work.paid(label),
            "seconds": None,
            "refused": None,
        }
        try:
            row["seconds"] = steady(run, self.device.sync, cell.made)
        except REFUSALS as refused:
            row["refused"] = str(refused)[:240]
        outcome = row["seconds"] or row["refused"]
        log.info("%s %s %s %s %s: %s", row["target"], row["function"], label, cell.kind, cell.shape, outcome)
        return row

    def _tensor(self, shape: Sequence[int], kind: str) -> Tensor:
        return krn.tensor(self.random.standard_normal(shape).astype(TYPES[kind]), device=self.device)

    def along(self) -> Iterator[Row]:
        for kind, (shape, axis) in product(HALVES, FOLDS):
            source = self._tensor(shape, kind)
            work = Work.lines(source, axis)
            cell = Cell("along", kind, (*shape, axis), work, int(work.nbytes) // 2)
            yield from self._bodies(along, cell, (source, "sum", axis), keepdims=False, out=from_sketch(source.dtype))

    def attended(self) -> Iterator[Row]:
        for kind, (batch, heads, rows, count, width) in product(TYPES, ATTENTIONS):
            queries = self._tensor((batch, heads, rows, width), kind)
            keys, values = (self._tensor((batch, heads, count, width), kind) for _ in range(2))
            out = krn.empty(queries.shape, dtype=queries.dtype, device=self.device)
            for causal in (False, True)[: 1 + (rows > 1)]:
                work = Work.attention(queries, keys, values, causal=causal)
                cell = Cell("attended", kind, (batch, heads, rows, count, width), work)
                yield from self._bodies(attended, cell, (queries, keys, values, out), causal=causal)

    def convolved(self) -> Iterator[Row]:
        for kind, (image, filters, settings) in product(HALVES, CONVOLUTIONS):
            x, w = self._tensor(image, kind), self._tensor(filters, kind)
            call = Call(conv=Conv(**settings), x=x, w=w)
            shape = (image[0], call.filters, *call.sizes[3 - call.rank :])
            out = krn.empty(shape, dtype=x.dtype, device=self.device)
            cell = Cell("convolved", kind, (*image, *filters), call.work)
            yield from self._bodies(convolved, cell, (x, w, out, call))

    def executed(self) -> Iterator[Row]:
        """A feed-forward layer as a graph: a product, a row bias and a GELU."""
        for kind, (m, k, n) in product(HALVES, LAYERS):
            graph, dtype = Graph(), GRAPH_TYPES[kind]
            x, w, b = graph.input((m, k), dtype), graph.input((k, n), dtype), graph.input((n,), dtype)
            graph.output((x @ w).bias(b).gelu())
            program = graph.compile().program
            tensors = (*(self._tensor(shape, kind) for shape in ((m, k), (k, n), (n,))), self._tensor((m, n), kind))
            cell = Cell("executed", kind, (m, k, n), Work.graph(program.ops))
            yield from self._bodies(executed, cell, (program, *tensors))

    def matmul(self) -> Iterator[Row]:
        target = self.device.target
        names = ("ours", "npu", "mps", "mpsgraph") if isinstance(target, Apple) else ("ours", "cublaslt")
        for kind, (m, n, k) in product(TYPES, PRODUCTS):
            a, b = self._tensor((m, k), kind), self._tensor((k, n), kind)
            out = krn.empty((m, n), dtype=a.dtype, device=self.device)
            types = read_types(a, b, target)
            problem = matmul_problem(a, b, types, target)
            cell = Cell("matmul", kind, (m, n, k), product_work(target, self.device.adapter, problem))
            for name in names:
                yield from self._pinned(name, cell, a, b, out)

    def scanned(self) -> Iterator[Row]:
        for kind, (shape, axis) in product(HALVES, SCANS):
            source = self._tensor(shape, kind)
            work = Work.lines(source, axis)
            cell = Cell("scanned", kind, (*shape, axis), work, int(work.nbytes) // 2)
            yield from self._bodies(scanned, cell, (source, axis, False, False, False))

    def stacked(self) -> Iterator[Row]:
        for kind, (batch, rows, inner, cols) in product(HALVES, STACKS):
            a, b = self._tensor((batch, rows, inner), kind), self._tensor((batch, inner, cols), kind)
            out = krn.empty((batch, rows, cols), dtype=a.dtype, device=self.device)
            cell = Cell("stacked", kind, (batch, rows, inner, cols), Work.stack(batch, rows, inner, cols))
            yield from self._bodies(stacked, cell, (a, b, out))


def main(out: Path, wanted: Sequence[str]) -> None:
    rows: list[Row] = []
    for device in krn.devices():
        if device.kind != "gpu":
            continue
        sweep = Sweep(device)
        with device:
            for name in wanted or FUNCTIONS:
                rows += getattr(sweep, name)()
                out.write_text(json.dumps(rows, indent=1))


main(Path(sys.argv[1]), sys.argv[2:])
