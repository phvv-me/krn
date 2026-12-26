"""The ordinary programs of the contact check, read from the plain data of `programs/*.toml`."""

import tomllib
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from textwrap import indent

import numpy as np

from krn import debug

PROGRAMS = Path(__file__).parent / "programs"
SMALL = 24

type Array = np.ndarray
type Operand = Array | int | float
type Size = Mapping[str, int]


@dataclass(frozen=True, kw_only=True)
class Computation:
    """One computation and the programs in which several people wrote it.

    alone: whether it is one program that stands for itself, so that Python's own run of it is the reference.
    arrays: gives the operands, arrays or plain numbers, for a random generator and the extents of a size.
    operands: the name of each operand.
    programs: the body of each program by the name of its style.
    reference: what the computation gives for its operands, in NumPy.
    refused: the programs that krn still refuses on some device, by name.
    result: the element type of what the programs store into `out`.
    within: how far a result may be from the reference, as a share of its largest value."""

    title: str
    alone: bool
    arrays: Callable[..., Sequence[Operand]]
    operands: tuple[str, ...]
    programs: Mapping[str, str]
    reference: Callable[..., Array]
    refused: Collection[str]
    result: str
    sizes: tuple[Size, ...]
    within: float

    def answer(self, operands: Sequence[Operand]) -> Array:
        """The reference over the operands in double precision, with one axis at least."""
        return np.atleast_1d(np.asarray(self.reference(*exact(operands))))

    def inputs(self, size: Size) -> list[Operand]:
        """The operands of a size, arrays of floats in single precision."""
        made = [(each, np.asarray(each)) for each in self.arrays(np.random.default_rng(0), **size)]
        kinds = [np.float32 if held.dtype.kind == "f" else np.int32 for _, held in made]
        return [held.astype(kind) if held.ndim else each for (each, held), kind in zip(made, kinds, strict=True)]

    def small(self) -> list[Size]:
        """The sizes cut down for Python, odd extents to odd ones and even to even."""
        return [{name: min(count, SMALL - count % 2) for name, count in size.items()} for size in self.sizes]

    def source(self, body: str, called: str, head: str) -> str:
        """A program as a module of its own: `head`, then `body` as that of the function `called`."""
        return f"{head}\ndef {called}({', '.join(self.operands)}, out):\n{indent(body.strip(), '    ')}\n"


def exact(operands: Sequence[Operand]) -> list[Operand]:
    """A copy of the operands, arrays of floats in double precision."""
    return [
        each.astype(np.float64 if each.dtype.kind == "f" else each.dtype) if isinstance(each, np.ndarray) else each
        for each in operands
    ]


def computations(file: Path) -> list[Computation]:
    """Every computation of a file of programs."""
    held = tomllib.loads(file.read_text())
    lines = ["import numpy as np", held.get("prelude", "")]
    for number, each in enumerate(held["computation"]):
        names, given = ", ".join(each["sizes"][0]), ", ".join(each["operands"])
        normal = ", ".join(f"0.5 + rng.standard_normal(({axes},))" for axes in each["operands"].values())
        lines += [f"def arrays_{number}(rng, {names}):", f"    return {each.get('make', f'[{normal}]')}"]
        reference = each.get("reference") or f"np.zeros(({each['shape']},))"
        lines += [f"def reference_{number}({given}):", f"    return {reference}"]
    made = vars(debug.from_text("\n".join(lines), f"contact_{file.stem}"))
    return [
        Computation(
            title=each["title"],
            alone="reference" not in each,
            arrays=made[f"arrays_{number}"],
            operands=tuple(each["operands"]),
            programs=each["programs"],
            reference=made[f"reference_{number}"],
            refused=each.get("refused", ()),
            result=each.get("result", "f32"),
            sizes=tuple(each["sizes"]),
            within=each.get("within", 1e-4),
        )
        for number, each in enumerate(held["computation"])
    ]


def files(names: Collection[str] = ()) -> list[Path]:
    """The files of programs, all of them or the named ones."""
    return [PROGRAMS / f"{name}.toml" for name in names] or sorted(PROGRAMS.glob("*.toml"))
