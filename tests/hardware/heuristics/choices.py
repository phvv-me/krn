"""What each rule and fact behind krn's plans costs against the best other choice, on every GPU of this machine.

`python choices.py measure <out.jsonl>` times probe kernels as krn plans them, then with one choice at a time made
another way: a fact of the target or a rule of the compiler. A choice that leaves the planned kernel alone is not timed.
Run it three times: the best reading of each plan stays, since clocks and other programs slow some of them.
`python choices.py judge <out.jsonl>...` prints what krn's own choice loses to the best one for each device: the mean,
the ninth decile and the worst, the one value that would do best everywhere, and the cells that lose most."""

import json
import logging
import re
from collections import defaultdict
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from itertools import product
from math import exp, isnan, log, nan
from pathlib import Path
from unittest.mock import patch

import numpy as np
from cyclopts import App
from pace import slope

import krn
from krn import Tensor, debug
from krn import types as T
from krn._internals.compat.tree_digest import package_digest
from krn._internals.il import row_walk
from krn._internals.il.passes import chunks
from krn._internals.il.row_walk import RowWalk
from krn._internals.launch import il_path
from krn.errors import CaptureError
from krn.facts.targets import CPU, Target
from krn.runtime.api import Device

logger = logging.getLogger("choices")

type Value = int | str
type Shape = tuple[int, ...]
type Forced = Callable[[Target, Value], AbstractContextManager]
type Cell = tuple[str, str, str, Shape]
type Plans = dict[Value, float]

CONFIRMED = 0.05
OWN = "own"
READINGS = 5
SHOWN = 1.1
NUMBERS = {"f16": T.f16, "f32": T.f32, "u32": T.u32}
LINES: Sequence[Shape] = ((1_000,), (100_000,), (10_000_000,))
GRIDS: Sequence[Shape] = ((1_000, 1_000), (100, 100_000), (5_000, 3_000))
ROWS: Sequence[Shape] = ((1, 1_000_000), (30, 100_000), (1_000, 1_000), (3_000, 300), (100_000, 100), (100_000, 30))
HEADS: Sequence[Shape] = ((300, 64, 1_000), (1_000, 32, 300), (4_000, 128, 4_000))
CUBES: Sequence[Shape] = ((100, 300, 16), (1_000, 1_000, 8), (30, 3_000, 300))
TYPES = {1: "Vector[T.{}]", 2: "Matrix[T.{}]", 3: "Tensor[T.{}, T.L[3]]"}
TEXT = """
from krn import Matrix, T, Tensor, Vector, items, kernel, math


@kernel
def {name}({parameters}) -> None:
    {loop}:
        {body}
"""


@dataclass(frozen=True, slots=True)
class Probe:
    """A kernel of one loop: each tensor with its axes by letter, the loop, its body and the shapes it is timed at.

    A shape gives the letters their sizes in the order the tensors name them, so attention's is queries, features, keys.
    """

    tensors: Mapping[str, str]
    loop: str
    body: str
    shapes: Sequence[Shape]

    def arguments(self, dtype: str, shape: Shape, device: Device) -> list[Tensor]:
        """Tensors of `shape`, whose sizes are the letters of the axes in order; `at` holds a random order."""
        sizes = dict(zip(dict.fromkeys("".join(self.tensors.values())), shape, strict=True))
        order = np.random.default_rng(0).permutation(shape[0]).astype(np.uint32)
        return [
            krn.tensor(order, device=device)
            if name == "at"
            else krn.ones(tuple(sizes[axis] for axis in axes), dtype=NUMBERS[dtype], device=device)
            for name, axes in self.tensors.items()
        ]

    def text(self, name: str, dtype: str) -> str:
        """The module that holds the kernel as `name` over numbers of `dtype`."""
        kinds = {each: "u32" if each == "at" else dtype for each in self.tensors}
        parameters = ", ".join(f"{each}: {TYPES[len(axes)].format(kinds[each])}" for each, axes in self.tensors.items())
        return TEXT.format(name=name, parameters=parameters, loop=self.loop, body=self.body)


ROW = "for i in items(len(x))"
PROBES: Mapping[str, Probe] = {
    "scale": Probe({"x": "n", "out": "n"}, "for i in items(x)", "out[i] = x[i] * 0.5 + 1.0", LINES),
    "gather": Probe({"x": "n", "at": "n", "out": "n"}, "for i in items(x)", "out[i] = x[at[i]]", LINES),
    "transpose": Probe({"x": "nm", "out": "mn"}, "for i, j in items(x)", "out[j, i] = x[i, j]", GRIDS),
    "columns": Probe({"x": "nm", "out": "m"}, "for j in items(x.shape[1])", "out[j] = x[:, j].sum()", GRIDS),
    "matvec": Probe({"x": "nm", "v": "m", "out": "n"}, ROW, "out[i] = x[i, :] @ v", GRIDS),
    "halves": Probe({"x": "nm", "out": "nm"}, ROW, "out[i, :] = x[i, :] * 0.5", ROWS),
    "total": Probe({"x": "nm", "out": "n"}, ROW, "out[i] = x[i, :].sum()", ROWS),
    "softmax": Probe({"x": "nm", "out": "nm"}, ROW, "out[i, :] = x[i, :].softmax()", ROWS),
    "running": Probe({"x": "nm", "out": "nm"}, ROW, "out[i, :] = x[i, :].cumsum()", ROWS),
    "attention": Probe(
        {"x": "nd", "k": "md", "v": "md", "out": "nd"}, ROW, "out[i, :] = (x[i, :] @ k.T).softmax() @ v", HEADS
    ),
}
UNSEEN: Mapping[str, Probe] = {
    "rms": Probe({"x": "nm", "out": "nm"}, ROW, "out[i, :] = x[i, :] / math.sqrt((x[i, :] ** 2).mean() + 1e-5)", ROWS),
    "distance": Probe({"x": "nm", "v": "m", "out": "n"}, ROW, "out[i] = ((x[i, :] - v[:]) ** 2).sum()", ROWS),
    "peaks": Probe({"x": "nm", "out": "n"}, ROW, "out[i] = x[i, :].max() - x[i, :].min()", ROWS),
    "fields": Probe({"x": "nm", "out": "nm"}, "for j in items(x.shape[1])", "out[:, j] = x[:, j].softmax()", GRIDS),
    "pooled": Probe({"x": "nmd", "out": "nd"}, ROW, "out[i, :] = x[i, :, :].mean(axis=0)", CUBES),
}
"""Probes that no number of a rule was chosen on, which show how the rules do on kernels they have not seen."""
KNOWN = {**PROBES, **UNSEEN}


def fact(name: str) -> Forced:
    """How a value of the target's fact `name` is forced."""
    return lambda target, value: patch.object(type(target), name, value)


def schedule(name: str) -> Forced:
    """How a value of the setting `schedule.<name>` is forced."""
    return lambda _, value: krn.configure(**{f"schedule.{name}": value})


@contextmanager
def width(_: Target, value: Value) -> Generator[None]:
    """Give each block that holds a whole row `value` threads."""
    with (
        patch.object(RowWalk, "threads", lambda *_: value),
        patch.object(chunks, "fold_threads", lambda *_, **__: value),
    ):
        yield


def chunk_width(_: Target, value: Value) -> AbstractContextManager:
    """Give each block that holds a chunk of a row `value` threads."""
    return patch.object(row_walk, "CUT_THREADS", value)


def pieces(_: Target, value: Value) -> AbstractContextManager:
    """Cut each row that lies beside its neighbours into `value` pieces, or give it a block at 0."""
    return patch.object(RowWalk, "pieces", lambda *_: value)


@contextmanager
def cut(_: Target, value: Value) -> Generator[None]:
    """Cut each long row into `value` chunks, or fewer where the row is short.

    Each thread keeps at least `row_walk.CHUNK_WALK` elements."""

    def count(elements: int, threads: int, _rows: int, _target: Target) -> int:
        return max(1, min(int(value), elements // (row_walk.CHUNK_WALK * threads)))

    counted = [patch.object(module, "chunk_count", count) for module in (row_walk, chunks)]
    shortened = patch.object(RowWalk, "shortened", lambda _walk, _target, _rows, pieces: pieces > 1)
    with counted[0], counted[1], shortened:
        yield


@contextmanager
def held(_: Target, value: Value) -> Generator[None]:
    """Give each short row a thread, a block of one group of lanes, or a group in a block of several."""
    packed = il_path.GroupsPass.run
    alone = patch.object(chunks.ChunkPass, "is_apart", lambda *_: value != "thread")
    kept = patch.object(il_path.GroupsPass, "run", packed if value == "shared" else lambda _self, kernel, _: kernel)
    with alone, kept:
        yield


CHOICES: Mapping[str, tuple[Forced, Sequence[Value]]] = {
    "access bytes": (fact("_wide_store_bytes"), (1, 4, 8, 16, 32, 64)),
    "pair bytes": (fact("pair_bytes"), (0, 4, 8, 16)),
    "grid items": (fact("grid_items"), (0, 1)),
    "reads ahead": (fact("reads_ahead"), (0, 4, 16)),
    "fills threads": (fact("fills_threads"), (0, 1)),
    "walks rows": (fact("walks_rows"), (0, 1)),
    "packs groups": (fact("packs_groups"), (0, 1)),
    "branch holds loads": (fact("branch_holds_loads"), (0, 1)),
    "extends index": (fact("extends_index"), (0, 1)),
    "run of items": (schedule("unroll"), (1, 2, 4, 8, 16)),
    "threads of items": (schedule("element_threads"), (64, 128, 256, 512)),
    "threads of a row": (width, (16, 32, 64, 128, 256, 512)),
    "threads of a chunk": (chunk_width, (64, 128, 256, 512)),
    "chunks of a row": (cut, (1, 4, 16, 64, 256)),
    "pieces of a line": (pieces, (0, 1, 4, 16, 50, 100, 250)),
    "short row on": (held, ("thread", "block", "shared")),
}


def planned(fold: krn.Kernel, arguments: Sequence[Tensor]) -> str:
    """The planned kernel without its name and the notes on its decisions."""
    text = str(fold.explain(*arguments).planned)
    return "\n".join(line for line in text.splitlines() if not re.match(r"\s*(decision|kernel) ", line))


def timed(device: Device, fold: krn.Kernel, arguments: Sequence[Tensor]) -> float:
    """Microseconds a launch of `fold` takes among many: the first reading that the next one confirms."""

    def launch(rounds: int) -> None:
        for _ in range(rounds):
            fold(*arguments)

    took = slope(device, launch)
    for _ in range(READINGS):
        before, took = took, slope(device, launch)
        if abs(took - before) < CONFIRMED * took:
            break
    return took * 1e6


def variants() -> Iterator[tuple[str, Value, Forced]]:
    """Each value of each choice, with what forces it."""
    for choice, (forced, values) in CHOICES.items():
        yield from ((choice, value, forced) for value in values)


def tried(device: Device, fold: krn.Kernel, arguments: Sequence[Tensor], own: str) -> float | None:
    """The time of the plan of `fold`: nan where it is krn's `own` plan, None where the device refuses it."""
    try:
        return timed(device, fold, arguments) if planned(fold, arguments) != own else nan
    except CaptureError as refused:
        logger.info("%s: %s", fold.name, str(refused).partition("\n")[0])
        return None


def readings(device: Device, name: str, dtype: str, shape: Shape) -> Iterator[tuple[str, Value, float | None]]:
    """The time of krn's own plan of the probe `name`, then of each other plan by its choice and value."""
    arguments = KNOWN[name].arguments(dtype, shape, device)

    def made(*variant: Value) -> krn.Kernel:
        label = re.sub(r"\W", "_", "_".join(map(str, (device.target.arch, name, dtype, *shape, *variant))))
        return getattr(debug.from_text(KNOWN[name].text(label, dtype), label), label)

    own = made(OWN)
    if (took := tried(device, own, arguments, "")) is None:
        return
    yield OWN, OWN, took
    text = planned(own, arguments)
    for choice, value, forced in variants():
        with forced(device.target, value):
            yield choice, value, tried(device, made(choice, value), arguments, text)
    yield OWN, OWN, timed(device, own, arguments)


def cells(names: Sequence[str], arch: str | None) -> Iterator[tuple[Device, str, str, Shape]]:
    """Each GPU here, or those of `arch`, with each of the probes `names`, number type and shape."""
    gpus = (device for device in krn.devices() if not isinstance(device.target, CPU))
    places = [device for device in gpus if arch in (None, device.target.arch)]
    for device, name, dtype in product(places, names, ("f16", "f32")):
        yield from ((device, name, dtype, shape) for shape in KNOWN[name].shapes)


app = App(help=__doc__)


@app.command
def measure(out: Path, *names: str, arch: str | None = None) -> None:
    """Append the readings of the probes `names` to the JSONL file `out`.

    Without names it reads all of `PROBES`, and without `arch` it reads them on every GPU."""
    source = package_digest(Path(krn.__file__).parent)
    for device, name, dtype, shape in cells(names or tuple(PROBES), arch):
        cell = {"arch": device.target.arch, "probe": name, "dtype": dtype, "shape": shape}
        found = [each for each in readings(device, name, dtype, shape) if each[2] is None or not isnan(each[2])]
        with out.open("a") as file:
            file.writelines(
                json.dumps(cell | {"choice": choice, "value": value, "us": us, "source": source}) + "\n"
                for choice, value, us in found
            )
        logger.info("%s %s %s %s: %d plans", *cell.values(), len(found) - 1)


@app.command
def judge(*paths: Path) -> None:
    """Print what krn's own choice loses to the best one, by device and choice.

    A choice that changed no plan of a device is named: a rule that moved since is no longer forced."""
    own, others = kept(paths)
    for arch in sorted({cell[0] for cell in own}):
        if idle := [choice for choice in CHOICES if (arch, choice) not in others]:
            logger.warning("%-9s no plan changed by: %s", arch, ", ".join(idle))
    for (arch, choice), found in sorted(others.items()):
        lost = sorted((own[cell] / min(own[cell], *plans.values()), cell) for cell, plans in found.items())
        values = {value for plans in found.values() for value in plans}
        whole = {value: _mean([plans.get(value, own[c]) / own[c] for c, plans in found.items()]) for value in values}
        best = min(whole, key=whole.__getitem__)
        logger.info(
            "%-9s %-19s %3d cells  loses %.3f mean %.2f p90 %.2f worst  best everywhere %s at %.3f",
            *(arch, choice, len(found), _mean([ratio for ratio, _ in lost]), lost[int(0.9 * len(lost))][0]),
            *(lost[-1][0], best, whole[best]),
        )
        for ratio, cell in reversed([each for each in lost[-3:] if each[0] > SHOWN]):
            plans = {value: round(us, 1) for value, us in found[cell].items()}
            logger.info("    %.2f %s %s %s own %.1f %s", ratio, *cell[1:], own[cell], plans)


def kept(paths: Sequence[Path]) -> tuple[Mapping[Cell, float], Mapping[tuple[str, str], Mapping[Cell, Plans]]]:
    """The best reading of krn's own plan of each cell, and of each other plan by device and choice.

    Only readings of the last source of a device count, since another source may plan the same cell another way."""
    own: dict[Cell, float] = {}
    others: dict[tuple[str, str], dict[Cell, Plans]] = defaultdict(lambda: defaultdict(dict))
    lines = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    last = {row["arch"]: row["source"] for row in lines}
    for row in (row for row in lines if row["source"] == last[row["arch"]] and row["us"] is not None and row["us"] > 0):
        cell = row["arch"], row["probe"], row["dtype"], tuple(row["shape"])
        plans = own if row["choice"] == OWN else others[row["arch"], row["choice"]][cell]
        key = cell if row["choice"] == OWN else row["value"]
        plans[key] = min(row["us"], plans.get(key, row["us"]))
    return own, others


def _mean(ratios: Sequence[float]) -> float:
    return exp(sum(map(log, ratios)) / len(ratios))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    app()
