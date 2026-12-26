"""The facts of one example, read from its common.toml: its KernelBench id, sizes, inputs, tolerance, work formulas and
the languages it does not run on. `data` loads the example's reference, since only a function can state it."""

import ast
import math
import operator
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import field, replace
from functools import cache
from itertools import pairwise, product
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np

from . import languages
from ._values import Param, value
from .minimize import DIALECTS
from .placement import RanOn

RUNG = "-rung"
GRID = "grid:"
SET = "set:"
MEMORY_SHARE = 0.4
RUNGS = 7
MIN_RUNGS = 5
_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


class Formula:
    """An arithmetic expression over an example's sizes, such as `4 * batch * dim1`, parsed with `ast`, never run."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._tree = ast.parse(text, mode="eval").body

    def __call__(self, sizes: Mapping[str, int]) -> float:
        return _evaluate(self._tree, sizes)


def _evaluate(node: ast.expr, sizes: Mapping[str, int]) -> float:
    match node:
        case ast.Constant(value=int() | float() as number):
            return float(number)
        case ast.Name(id=name):
            return float(sizes[name])
        case ast.BinOp(left=left, op=op, right=right):
            return _OPERATORS[type(op)](_evaluate(left, sizes), _evaluate(right, sizes))
        case ast.IfExp(test=ast.Compare(left=left, ops=[ast.Lt()], comparators=[right]), body=yes, orelse=no):
            branch = yes if _evaluate(left, sizes) < _evaluate(right, sizes) else no
            return _evaluate(branch, sizes)
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -_evaluate(operand, sizes)
    raise ValueError(f"unsupported term in a work formula: {ast.dump(node)}")


@value
class Check:
    """The oracle past the whole-output budget: `samples` rows of the leading axis, the size name `batch`, are checked.
    With `equal_nan`, a NaN in the output matches a NaN of the reference, so the codes of a NaN-producing format
    compare. With `mean`, the output is a mean over the rows of `batch` (a loss), so no row of it can be sampled: the
    reference runs on chunks of rows and their results are joined, weighted by their rows, and the whole output is
    checked. With `full_inputs`, the reference accepts the full inputs and a `rows` keyword selecting the output
    rows, so global statistics still include every input."""

    batch: str
    equal_nan: bool = False
    samples: int = 8
    mean: bool = False
    full_inputs: bool = False
    max_whole_ops: int | None = None


@value
class Input:
    """One input: its dtype, its shape in size names, its range, its distribution and its leading edge values. The
    distributions are `uniform`, `normal` and `bits` (every bit pattern of an integer dtype alike), drawn from the seed,
    and `codes`: the bit patterns of its dtype in order, every pattern of a dtype of 16 bits or fewer, or the inclusive
    `code_range` [low, high] of any dtype. The shape is the pattern count. `bits` and `codes` read no range, which is
    then 0."""

    distribution: str
    dtype: str
    edges: tuple[float, ...]
    high: float
    low: float
    shape: tuple[str, ...]
    code_range: tuple[int, int] | None = None


@value
class Tolerance:
    """The absolute and relative tolerance an output must meet against the float64 reference, and `ulp`, the error
    within which the versions of the example agree: a version inside `atol` and `rtol` and outside `ulp` is `loose`
    (`kbench.data.Data`). None where the example states no agreement bound yet. `types` holds the bounds a number type
    states in its own `[tolerance.<type>]` table, over the example's, where a correct kernel's error grows with the
    type faster than its spacing widens `rtol`: a flash kernel rounds its probabilities to the input type.

    `growth` is the least `atol` as a formula over the sizes, for an output that sums many terms and may land near 0:
    its rounding error follows the sum of the terms' magnitudes, which no share of the output bounds."""

    atol: float
    rtol: float
    ulp: float | None = None
    growth: Formula | None = None
    types: dict[str, Tolerance] = field(default_factory=dict)

    @classmethod
    def parse(cls, table: Mapping[str, float | dict[str, float]]) -> Tolerance:
        """The `[tolerance]` table of a common.toml, whose sub-tables are the types' own."""
        bounds = {name: bound for name, bound in table.items() if not isinstance(bound, dict)}
        types = {name: cls.parse(bounds | own) for name, own in table.items() if isinstance(own, dict)}
        growth = Formula(str(bounds.pop("growth"))) if "growth" in bounds else None
        return cls(**bounds, growth=growth, types=types)

    def of(self, dtype: str | None, sizes: Mapping[str, int]) -> Tolerance:
        """The bounds of an output of the type `dtype` at `sizes`, the example's own where it is None."""
        found = self if dtype is None else self.types.get(dtype, self)
        return found if found.growth is None else replace(found, atol=max(found.atol, found.growth(sizes)))


@value
class Work:
    """The operations of one run, counted in `unit`, and the bytes it moves, as formulas over the sizes. `direct` says
    `ops` counts the direct algorithm, which a faster one (a convolution's Winograd or FFT route) may beat, so the
    operation rate of a row cannot show it impossible."""

    nbytes: Formula
    ops: Formula
    unit: str
    fixed_bytes: Formula | None = None
    direct: bool = False

    def moved(self, sizes: dict[str, int], dtype: str | None) -> float:
        """Scale the float32 traffic to the input width. Fixed-width operands keep their declared bytes."""
        width = 4 if dtype is None else np.dtype(getattr(ml_dtypes, dtype, dtype)).itemsize
        fixed = self.fixed_bytes(sizes) if self.fixed_bytes is not None else 0
        return (self.nbytes(sizes) - fixed) * width / 4 + fixed


@value
class Common:
    """The facts of one example. `folder` holds its common.toml, its reference and its versions. `runs_on` maps a
    machine vendor to the devices this example declares its languages run on there, over the registry's defaults.
    `types` names the number types the example also runs at, beside its inputs' own, and `typed` the languages
    whose version is written for every one of them. `grid` maps axes of the sizes to the extents a scaling grid takes
    them through, every combination over the sizes of `kb`. `seed` is the folder's, which a board session replaces with
    its own (`--bench-seed`, its campaign replicate's, or one drawn a session), so no version knows its inputs from
    common.toml.

    A folder may hold a family: `problems` names its `[problems.<name>]` tables, each of which overrides the folder's
    facts for one problem and gives the `params` its versions and its reference read. `problem` is the one loaded."""

    check: Check | None
    folder: Path
    decade_axes: tuple[str, ...] = ()
    minimum_extent: dict[str, int]
    extent_multiple: dict[str, int]
    grid: dict[str, tuple[int, ...]]
    inputs: dict[str, Input]
    kernelbench_id: int | None
    kernelbench_level: int | None
    milestone: int | None
    params: dict[str, Param]
    problem: str | None
    problems: tuple[str, ...]
    provenance: dict[str, dict[str, str]]
    runs_on: dict[str, dict[str, RanOn]]
    seed: int
    sizes: dict[str, dict[str, int]]
    title: str
    tolerance: Tolerance
    topics: tuple[str, ...]
    operation: str = ""
    sparse_input: str | None = None
    sparse_pattern: str = "blocked"
    sparsity: str = "dense"
    input_revision: int = 1
    native_only: bool = False
    fixed_size: str | None = None
    encoded: tuple[str, ...] = ()
    native_kernels: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    types_by_language: dict[str, tuple[str, ...]] = field(default_factory=dict)
    typed: tuple[str, ...]
    types: tuple[str, ...]
    unsupported: dict[str, str]
    work: Work

    @classmethod
    @cache
    def load(cls, folder: Path, problem: str | None = None) -> Common:
        """The facts that the common.toml of `folder` states, for `problem` of a family, its first when None."""
        data = tomllib.loads((folder / "common.toml").read_text())
        problems = data.pop("problems", {})
        problem = problem or next(iter(problems), None)
        if problem is not None:
            data = _over(data, problems[problem])
        return cls(
            check=Check(**data["check"]) if "check" in data else None,
            folder=folder,
            sparse_input=data.get("sparse_input"),
            sparse_pattern=data.get("sparse_pattern", "blocked"),
            decade_axes=tuple(data.get("decade_axes", ())),
            minimum_extent=data.get("minimum_extent", {}),
            extent_multiple=data.get("extent_multiple", {}),
            grid={axis: tuple(extents) for axis, extents in data.get("grid", {}).items()},
            inputs={
                name: Input(
                    distribution=values["distribution"],
                    dtype=values["dtype"],
                    edges=tuple(values.get("edges", ())),
                    high=values.get("high", 0.0),
                    low=values.get("low", 0.0),
                    shape=tuple(values["shape"]),
                    code_range=tuple(values["code_range"]) if "code_range" in values else None,
                )
                for name, values in data["inputs"].items()
            },
            kernelbench_id=data.get("kernelbench_id"),
            kernelbench_level=data.get("kernelbench_level"),
            milestone=data.get("milestone"),
            params=data.get("params", {}),
            problem=problem,
            problems=tuple(problems),
            provenance=data.get("provenance", {}),
            runs_on={
                vendor: {language: RanOn(device) for language, device in table.items()}
                for vendor, table in data.get("runs_on", {}).items()
            },
            seed=data["seed"],
            sizes=data["sizes"],
            title=data["title"],
            tolerance=Tolerance.parse(data["tolerance"]),
            topics=tuple(data.get("topics", ())),
            operation=data.get("operation", ""),
            input_revision=data.get("input_revision", 1),
            native_only=data.get("native_only", False),
            fixed_size=data.get("fixed_size"),
            encoded=tuple(data.get("types", {}).get("encoded", ())),
            native_kernels=data.get("types", {}).get("native", {}),
            types_by_language={
                name: tuple(kinds) for name, kinds in data.get("types", {}).get("by_language", {}).items()
            },
            typed=tuple(data.get("types", {}).get("languages", ())),
            types=tuple(data.get("types", {}).get("names", ())),
            unsupported=data.get("unsupported", {}),
            work=Work(
                nbytes=Formula(data["work"]["bytes"]),
                ops=Formula(data["work"]["ops"]),
                unit=data["work"]["unit"],
                fixed_bytes=Formula(data["work"]["fixed_bytes"]) if "fixed_bytes" in data["work"] else None,
                direct=data["work"].get("direct", False),
            ),
        )

    @property
    def name(self) -> str:
        """The example's name in rows and files: the problem's in a family, else the folder's."""
        return self.problem or self.folder.name

    @classmethod
    def matching(
        cls, folder: Path, *, name: str | None, operation: str | None, dimensions: str | None, presets: str | None
    ) -> list[Common]:
        """Select cases before splitting a sweep or generating its pytest items."""
        first = cls.load(folder)
        axes = {field.partition("=")[0] for field in dimensions.split(",")} if dimensions else set()
        named = set(presets.split(",")) if presets and presets not in {"auto", "decades"} and not dimensions else set()
        selected = []
        for member in first.problems or (first.name,):
            if name is not None and member != name:
                continue
            case = first if member == first.name else cls.load(folder, member)
            if (
                (operation is None or operation.casefold() == case.operation.casefold())
                and (not axes or axes <= case.largest.keys())
                and (not named or not named.isdisjoint(case.sizes))
            ):
                selected.append(case)
        return selected

    @property
    def largest(self) -> dict[str, int]:
        """The declared dimensions that an explicit size overrides."""
        return next(self.sizes[name] for name in ("kb", "mid", "small") if name in self.sizes)

    def at(self, size_class: str) -> dict[str, int]:
        """The sizes of a size class the toml states, of a rung of the ladder under one, or of a cell of the grid."""
        if size_class.startswith(GRID):
            axes = (part.partition("=") for part in size_class.removeprefix(GRID).split(","))
            return {**self.sizes["kb"], **{axis: int(extent) for axis, _, extent in axes}}
        if size_class.startswith(SET):
            base = self.largest
            named = {
                axis: int(extent) for axis, _, extent in (term.partition("=") for term in size_class[4:].split(","))
            }
            if unknown := named.keys() - base.keys():
                raise ValueError(f"{self.folder.name} has no size {sorted(unknown)}; its sizes are {sorted(base)}")
            if any(extent < 0 for extent in named.values()):
                raise ValueError(f"size overrides must be nonnegative, got {named}")
            return base | named
        return {**self.sizes, **self.ladder(size_class.partition(RUNG)[0])}[size_class]

    def required_bytes(self, sizes: dict[str, int]) -> int:
        """Budget at least the declared input storage and the manifest's full input/output traffic."""
        inputs = sum(
            math.prod(sizes[axis] for axis in spec.shape) * np.dtype(spec.dtype).itemsize
            for spec in self.inputs.values()
        )
        return max(inputs, math.ceil(self.work.nbytes(sizes)))

    def decades(self) -> tuple[str, ...]:
        """Seven decimal side lengths from one to a million along every declared scaling axis."""
        return self.scaled_sizes(tuple(10**power for power in range(7)))

    def scaled_sizes(self, extents: tuple[int, ...]) -> tuple[str, ...]:
        """Apply each configured size to the dimensions this case varies."""
        axes = self.decade_axes
        if not axes or len(set(axes)) != len(axes) or not set(axes) <= self.largest.keys():
            raise ValueError(f"{self.folder.name} needs distinct decade_axes from its input shape for a decade sweep")
        return tuple(SET + ",".join(f"{axis}={extent}" for axis in axes) for extent in extents)

    def cells(self, memory_bytes: int) -> tuple[str, ...]:
        """The cells of the scaling grid, smallest traffic first: the sizes of `kb` with each axis of `[grid]` at each
        of its extents, every combination that moves at most `MEMORY_SHARE` of the device memory."""
        names = (
            GRID + ",".join(f"{axis}={extent}" for axis, extent in zip(self.grid, extents, strict=True))
            for extents in product(*self.grid.values())
        )
        moved = {name: self.work.nbytes(self.at(name)) for name in names}
        return tuple(
            sorted(
                (name for name, nbytes in moved.items() if nbytes <= MEMORY_SHARE * memory_bytes), key=moved.__getitem__
            )
        )

    def types_for(self, language: str) -> tuple[str, ...]:
        """Formats the version can actually consume, including its own additional implementations. A language that
        takes another's file (torch.compile, TLX) consumes what that file declares too."""
        base = languages.get(language).base
        names = (language, base) if base else (language,)
        common = self.types if any(name in self.typed for name in names) else ()
        declared = (kind for name in names for kind in self.types_by_language.get(name, ()))
        return tuple(dict.fromkeys((*common, *declared)))

    def expected(self, language: str, vendor: str) -> RanOn:
        """Where `language` runs on a machine of `vendor`: this example's `[runs_on]` entry, else the registry's."""
        return self.runs_on.get(vendor, {}).get(language, languages.get(language).expected_for(vendor))

    def ladder(self, top: str) -> dict[str, dict[str, int]]:
        """The scaling ladder under the size class `top`, smallest rung first.

        A rung is the sizes of `top` with the batch axis of the `[check]` table at one of up to RUNGS extents, spaced
        geometrically from one row to its extent in `top`, so the work of a rung is linear in its extent and the last
        rung is `top` itself. An example has no rungs when it has
        no `[check]` table, so no batch axis; when the axis is too short for MIN_RUNGS distinct extents; or when its
        operations or bytes do not grow with the axis (a histogram's bins), since no rate is read over equal work."""
        if self.check is None or top not in self.sizes:
            return {}
        axis = self.check.batch
        extent = self.sizes[top][axis]
        extents = sorted({max(1, round(extent ** (step / (RUNGS - 1)))) for step in range(RUNGS)})
        rungs = {f"{top}{RUNG}{position}": {**self.sizes[top], axis: rows} for position, rows in enumerate(extents)}
        grows = all(
            formula(below) < formula(above)
            for formula in (self.work.ops, self.work.nbytes)
            for below, above in pairwise(rungs.values())
        )
        return rungs if grows and len(rungs) >= MIN_RUNGS else {}

    def timed_size(self, memory_bytes: int) -> str:
        """The largest of `kb` and `mid` that moves at most 40 percent of the device memory, else `small`."""
        budget = MEMORY_SHARE * memory_bytes
        runs = {name: self.work.nbytes(self.sizes[name]) for name in ("kb", "mid") if name in self.sizes}
        return max((name for name, nbytes in runs.items() if nbytes <= budget), key=runs.__getitem__, default="small")


def _over(base: dict[str, Any], above: dict[str, Any]) -> dict[str, Any]:
    """`base` with the keys of `above` over it, table by table."""
    merged = dict(base)
    for key, over in above.items():
        below = merged.get(key)
        merged[key] = _over(below, over) if isinstance(below, dict) and isinstance(over, dict) else over
    return merged


def is_version(path: Path) -> bool:
    """Whether `path` is a version file: an underscore-named Python file, or one in a language `minimize` reads, in an
    example's folder, the one that holds its `common.toml`, wherever the project keeps its examples. Pytest collects
    these and the token census counts them, and no other file."""
    stem = path.stem
    return (
        path.suffix in (".py", *DIALECTS)
        and stem.startswith("_")
        and not stem.startswith("__")
        and (path.parent / "common.toml").is_file()
    )
