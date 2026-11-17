"""The index-string notation of `Tensor.ein`: the parser and the solver, over axis names and lengths only.

`x.ein("a [b] -> a", op="sum")` names every axis. Unbracketed axes are the loop and stay in the output, bracketed axes
are reduced by `op`, and an output group `(a b)` flattens two axes. Two inputs with no `op` contract their one shared
axis, a matrix product. Two inputs with `op="subtract"` or `"multiply"` combine elementwise, every axis named on both
and in the output. The forms this notation runs are the only ones accepted: any other expression is refused by name,
with the form to write instead. The lowering is `krn.lib.tensor_ein`.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from typing import Literal, TypeIs

from krn._internals.dataclass import value
from krn.errors import EinError

type Reduction = Literal["sum", "mean", "max", "min"]
type Elementwise = Literal["add", "subtract", "multiply"]
type Op = Reduction | Elementwise
type Group = tuple[str, ...]

REDUCTIONS: tuple[Reduction, ...] = ("sum", "mean", "max", "min")
ELEMENTWISE: tuple[Elementwise, ...] = ("add", "subtract", "multiply")


def is_reduction(op: str) -> TypeIs[Reduction]:
    """Whether `op` names one of the reductions `ein` runs."""
    return op in REDUCTIONS


def is_elementwise(op: str) -> TypeIs[Elementwise]:
    """Whether `op` names one of the elementwise combinations `ein` runs on two inputs."""
    return op in ELEMENTWISE


_TOKEN = re.compile(r"[A-Za-z_]\w*|\d+|->|\S")
_NAME = re.compile(r"[A-Za-z_]\w*")


@value
class Operand:
    """One input: its axis names in order, and the names inside brackets, which the op reduces."""

    names: tuple[str, ...]
    reduced: tuple[str, ...]


@value
class Expression:
    """A parsed expression: its inputs, and its output as one group per axis (`()` is a new length-one axis)."""

    operands: tuple[Operand, ...]
    output: tuple[Group, ...]


@cache
def parse(expression: str) -> Expression:
    """The inputs and the output of `expression`, every axis named. An ellipsis, a digit or split group in an input and
    a concatenation are refused, since slice 1 writes each axis out."""
    if "..." in expression:
        raise EinError(
            f"{expression!r} has an ellipsis `...`, which slice 1 does not run: name every axis, as in `a [b c] -> a`"
        )
    inputs, arrow, output = expression.partition("->")
    if not arrow:
        raise EinError(f"{expression!r} has no output: write `inputs -> output`, as in `a [b] -> a`")
    operands = tuple(_operand(text, index) for index, text in enumerate(inputs.split(","), start=1))
    return Expression(operands=operands, output=_output(output))


def _operand(text: str, index: int) -> Operand:
    names: list[str] = []
    reduced: list[str] = []
    bracketed = False
    for token in _TOKEN.findall(text):
        if token == "[" and not bracketed:
            bracketed = True
        elif token == "]" and bracketed:
            bracketed = False
        elif _NAME.fullmatch(token):
            names.append(token)
            if bracketed:
                reduced.append(token)
        else:
            raise EinError(
                f"input {index} has `{token}`, which slice 1 does not run in an input: name each axis, and put `[` `]` "
                "around the axes an op reduces; digits, split groups `(a b)` and `+` are not in slice 1"
            )
    if bracketed:
        raise EinError(f"input {index} opens `[` and never closes it")
    return Operand(names=tuple(names), reduced=tuple(reduced))


def _output(text: str) -> tuple[Group, ...]:
    groups: list[Group] = []
    flat: list[str] | None = None
    for token in _TOKEN.findall(text):
        if token == "(" and flat is None:
            flat = []
        elif token == ")" and flat:
            groups.append(tuple(flat))
            flat = None
        elif _NAME.fullmatch(token):
            if flat is None:
                groups.append((token,))
            else:
                flat.append(token)
        elif token == "1" and flat is None:
            groups.append(())
        else:
            raise EinError(
                f"the output has `{token}`: write each output axis as a name, a flattened group `(a b)`, or `1` for a "
                "new length-one axis"
            )
    if flat is not None:
        raise EinError("the output opens `(` and never closes it")
    return tuple(groups)


def solve(expression: Expression, shapes: Sequence[tuple[int, ...]], op: Op | None) -> Mapping[str, int]:
    """The length of every axis, after checking each input's rank and lengths and the form that `op` names."""
    if len(shapes) != len(expression.operands):
        raise EinError(
            f"the expression has {len(expression.operands)} inputs and {len(shapes)} tensors were given: the tensor "
            "the method is called on comes first, then the others, in the order of the inputs"
        )
    lengths: dict[str, int] = {}
    for index, (operand, shape) in enumerate(zip(expression.operands, shapes, strict=True), start=1):
        if len(shape) != len(operand.names):
            raise EinError(
                f"input {index} has rank {len(shape)} (shape {shape}) but its expression names {len(operand.names)} "
                "axes: name every axis of the tensor"
            )
        if len(set(operand.names)) != len(operand.names):
            raise EinError(
                f"input {index} names an axis twice: a diagonal is not in slice 1, so give each axis of an input its "
                "own name"
            )
        for name, extent in zip(operand.names, shape, strict=True):
            if lengths.setdefault(name, extent) != extent:
                raise EinError(
                    f"axis `{name}` has length {extent} in input {index} but {lengths[name]} in an earlier input: the "
                    "names of axes that must match are equal, so rename one of them"
                )
    _check_form(expression, op)
    return lengths


def _check_form(expression: Expression, op: Op | None) -> None:
    if op is not None and op not in (*REDUCTIONS, *ELEMENTWISE):
        raise EinError(
            f"op={op!r} is not run: the reductions are {', '.join(REDUCTIONS)} (one input), and the elementwise "
            f"ops are {', '.join(ELEMENTWISE)} (two inputs); other ops are refused by name"
        )
    names = [name for group in expression.output for name in group]
    if len(set(names)) != len(names):
        raise EinError(f"the output names an axis twice in {names}: write each output axis once")
    operands = expression.operands
    if len(operands) == 1 and op is not None and op in ELEMENTWISE:
        raise EinError(f"op={op!r} combines two inputs elementwise: name the second input, as in `a b, a b -> a b`")
    if len(operands) == 1:
        _check_single(operands[0], expression.output, op)
    elif len(operands) == 2 and op is None and len(operands[0].names) == 3:
        _check_batched(operands[0], operands[1], expression.output)
    elif len(operands) == 2 and op is None:
        _check_matmul(operands[0], operands[1], expression.output)
    elif len(operands) == 2 and op is not None and op in ELEMENTWISE:
        _check_elementwise(operands[0], operands[1], expression.output, op)
    else:
        raise EinError(
            f"{len(operands)} inputs with op={op!r}: one input takes a reduction, two inputs take add, subtract or "
            "multiply, and two inputs with no op are a matrix product"
        )


def _check_view(operand: Operand, kept: set[str]) -> None:
    """One input with no op is a view: it brackets nothing, and the output holds each of its axes once."""
    if operand.reduced:
        raise EinError(
            'brackets name the axes an op reduces: pass op="sum", "mean", "max" or "min", or drop the brackets '
            "for a view"
        )
    if kept != set(operand.names):
        raise EinError(
            f"the output {sorted(kept)} must hold each input axis {list(operand.names)} once: an axis left out is "
            "reduced, so bracket it and pass an op, as in `a [b] -> a`"
        )


def _check_single(operand: Operand, output: Iterable[Group], op: Op | None) -> None:
    kept = {name for group in output for name in group}
    if op is None:
        _check_view(operand, kept)
        return
    if not operand.reduced:
        raise EinError(f"op={op!r} reduces nothing: bracket the axes it reduces, as in `a [b] -> a`")
    loop = {name for name in operand.names if name not in operand.reduced}
    if kept != loop:
        raise EinError(
            f"the output must hold exactly the unbracketed axes {sorted(loop)}, but holds {sorted(kept)}: a bracketed "
            "axis is reduced, so it is left out of the output"
        )


def _check_batched(a: Operand, b: Operand, output: tuple[Group, ...]) -> None:
    if a.reduced or b.reduced:
        raise EinError("brackets name the axes an op reduces: a batched product takes no brackets")
    if len(b.names) != 3 or (a.names[0], a.names[2]) != (b.names[0], b.names[1]):
        raise EinError(
            "a batched product is `b m k, b k n -> b m n`: the batch axis leads both inputs and the output, and the "
            f"contracted axis is last in the first input and second in the second; got `{' '.join(a.names)}` and "
            f"`{' '.join(b.names)}`"
        )
    batch, rows, cols = a.names[0], a.names[1], b.names[2]
    if len({batch, rows, a.names[2], cols}) != 4:
        raise EinError(
            f"a batched product names four different axes, but its inputs name {list(a.names)} and {list(b.names)}"
        )
    if output != ((batch,), (rows,), (cols,)):
        raise EinError(
            f"the output of a batched product must be `{batch} {rows} {cols}`: the batch, then the rows and columns"
        )


def _check_matmul(a: Operand, b: Operand, output: tuple[Group, ...]) -> None:
    if a.reduced or b.reduced:
        raise EinError(
            'brackets name the axes an op reduces: a matrix product takes no brackets, so pass op="sum" for a reduction'
        )
    if len(a.names) != 2 or len(b.names) != 2:
        raise EinError(
            f"two inputs with no op are a matrix product of two matrices, but they name {len(a.names)} and "
            f"{len(b.names)} axes: write each as two axes, and pass an op for other forms"
        )
    shared = set(a.names) & set(b.names)
    if len(shared) != 1:
        raise EinError(
            f"the inputs share {len(shared)} axes, and a matrix product contracts exactly one, as in `m k, k n -> m n`"
        )
    (contracted,) = shared
    rows = next(name for name in a.names if name != contracted)
    cols = next(name for name in b.names if name != contracted)
    if output not in (((rows,), (cols,)), ((cols,), (rows,))):
        raise EinError(
            f"the output must be `{rows} {cols}` or `{cols} {rows}`: the two free axes, each once; the contracted axis "
            f"`{contracted}` is summed, so it is left out"
        )


def _check_elementwise(a: Operand, b: Operand, output: tuple[Group, ...], op: Elementwise) -> None:
    if a.reduced or b.reduced:
        raise EinError(f"brackets name the axes an op reduces, and `{op}` reduces nothing: write each axis unbracketed")
    if any(len(group) != 1 for group in output):
        raise EinError(
            f"`{op}` keeps every axis, so the output names single axes: a flattened group `(a b)` is not in this form, "
            "so flatten the result after the op, with a view"
        )
    kept = {name for group in output for name in group}
    for index, operand in enumerate((a, b), start=1):
        missing = sorted(kept - set(operand.names))
        if missing:
            raise EinError(
                f"input {index} has no axis {missing}, so `{op}` would broadcast it across them: broadcasting is not "
                f"built yet, so copy input {index} to the full shape first (numpy's broadcast_to on the host, then "
                "krn.tensor) and pass that"
            )
        dropped = sorted(set(operand.names) - kept)
        if dropped:
            raise EinError(
                f"input {index} has axis {dropped} that the output drops, but `{op}` keeps every axis: reduce that "
                'axis first with op="sum" (or mean, max, min), bracketed, as in `a [b] -> a`'
            )
