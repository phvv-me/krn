"""The facts of one example, read from its common.toml: its KernelBench id, sizes, inputs, tolerance, work formulas and
the languages it does not run on. `data` loads the example's reference, since only a function can state it."""

import ast
import math
import operator
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import field, replace
from functools import cache
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np

from . import languages
from ._values import Param, value
from .placement import RanOn

SET = "set:"
MEMORY_SHARE = 0.4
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
class Calls:
    """The structures a language has a real call for, and why it has none for the folder's others."""

    structures: tuple[str, ...]
    otherwise: str


@value
class Common:
    """The facts of one example. `folder` holds its common.toml, its reference and its versions. `runs_on` maps a
    machine vendor to the devices this example declares its languages run on there, over the registry's defaults.
    `types` names the number types the example also runs at, beside its inputs' own, and `typed` the languages
    whose version is written for every one of them. `seed` is the folder's, which a board session replaces with
    its own (`--bench-seed`, its campaign replicate's, or one drawn a session), so no version knows its inputs from
    common.toml.

    A folder may hold a family: `problems` names its `[problems.<name>]` tables, each of which overrides the folder's
    facts for one problem and gives the `params` its versions and its reference read. `problem` is the one loaded.
    `[covers]` lists the problems a language's version solves where it does not solve them all.

    `structures` names the structures the workload makes sense for, and only those are its cells. Each is the
    structure of `structured_input`, but for `result_structure`: there every input is dense and the result has it.
    `calls` lists the structures a language has a call for where it does not have one for each. `structure` is the one
    this case runs."""

    check: Check | None
    folder: Path
    decade_axes: tuple[str, ...] = ()
    minimum_extent: dict[str, int]
    extent_multiple: dict[str, int]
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
    structured_input: str | None = None
    structures: tuple[str, ...] = ()
    result_structure: str | None = None
    calls: dict[str, Calls] = field(default_factory=dict)
    sparse_pattern: str = "blocked"
    structure: str = "dense"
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
            structured_input=data.get("structured_input"),
            structures=tuple(data["structures"]) if "structured_input" in data else (),
            result_structure=data.get("result_structure"),
            calls={
                language: Calls(structures=tuple(call["structures"]), otherwise=call["otherwise"])
                for language, call in data.get("calls", {}).items()
            },
            sparse_pattern=data.get("sparse_pattern", "blocked"),
            decade_axes=tuple(data.get("decade_axes", ())),
            minimum_extent=data.get("minimum_extent", {}),
            extent_multiple=data.get("extent_multiple", {}),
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
            unsupported={
                language: f"unsupported: this version solves {', '.join(names)}"
                for language, names in data.get("covers", {}).items()
                if problem not in names
            }
            | data.get("unsupported", {}),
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
        named = set(presets.split(",")) if presets and presets != "auto" and not dimensions else set()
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
        """The sizes of a size class the toml states, or of explicit extents (`set:<axis>=<extent>,...`). A symmetric
        operand is square: its columns take the extent of its rows."""
        sizes = self._stated(size_class)
        if self.structured_input is None or self.structure != "symmetric" or self.structure == self.result_structure:
            return sizes
        rows, columns = self.inputs[self.structured_input].shape
        return sizes | {columns: sizes[rows]}

    def _stated(self, size_class: str) -> dict[str, int]:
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
        return self.sizes[size_class]

    def cells(self, requested: str | None) -> tuple[str, ...]:
        """The structures `--bench-structure` runs this case in: every one it takes without the option, the named one,
        `all` those of a structured case, and `dense` for a case that has none."""
        taken = self.structures or ("dense",)
        return self.structures if requested == "all" else tuple(each for each in taken if requested in (None, each))

    def required_bytes(self, sizes: dict[str, int]) -> int:
        """Budget at least the declared input storage and the manifest's full input/output traffic."""
        inputs = sum(
            math.prod(sizes[axis] for axis in spec.shape) * np.dtype(spec.dtype).itemsize
            for spec in self.inputs.values()
        )
        return max(inputs, math.ceil(self.work.nbytes(sizes)))

    def lacks(self, language: str) -> str | None:
        """Why `language` has no call for this case's structure, None where it has one. A language that takes
        another's file answers as that one does."""
        call = self.calls.get(language) or self.calls.get(languages.get(language).base or language)
        return None if call is None or self.structure in call.structures else f"unsupported: {call.otherwise}"

    def scaled_sizes(self, extents: tuple[int, ...]) -> tuple[str, ...]:
        """Apply each configured size to the dimensions this case varies."""
        axes = self.decade_axes
        if not axes or len(set(axes)) != len(axes) or not set(axes) <= self.largest.keys():
            raise ValueError(f"{self.folder.name} needs distinct decade_axes from its input shape")
        return tuple(SET + ",".join(f"{axis}={extent}" for axis in axes) for extent in extents)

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
    """Whether `path` is a version file, the only files pytest collects here: an underscore-named Python file in an
    example's folder, the one that holds its `common.toml`."""
    named = path.suffix == ".py" and path.stem.startswith("_") and not path.stem.startswith("__")
    return named and (path.parent / "common.toml").is_file()
