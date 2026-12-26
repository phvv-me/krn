"""What an ordinary program means, worked out by Python over NumPy arrays with nothing of krn in it.

Statements run once and in order. The passes of a loop over `items` run at once: other passes may run between any two
statements of a pass. A name that a pass assigns is its own, but for one that it reads before, as `total` in
`total += x[i]`, which all passes share. A program has a meaning where every order tried gives one answer, and krn has
to give that answer or to refuse the program."""

import ast
import random
import re
from collections.abc import Callable, Collection, Generator, Iterable, Mapping
from itertools import product

import numpy as np
from scipy import special

from krn import debug

from .programs import Array, Computation, Size, exact

HEAD = "from tests.contact.meaning import {order} as _run, items, math\n\n"
MISSING: Mapping[str, Callable[..., Array]] = {"fma": lambda a, b, c: a * b + c, "rsqrt": lambda x: 1 / np.sqrt(x)}
NAMED = re.compile(r"'(\w+)'")
ORDERS = ("in_order", "reversed_order", "in_step", "shuffled")

type Pass = Callable[[int | tuple[int, ...]], Generator[None]]
type Places = Iterable[int | tuple[int, ...]]


class _Math:
    """The functions of `krn.math` by the same names, as NumPy and SciPy compute them."""

    def __getattr__(self, name: str) -> Callable[..., Array] | float:
        found = MISSING.get(name) or getattr(np, name, None) or getattr(special, name, None)
        if found is None:
            raise AttributeError(f"neither NumPy nor SciPy has `{name}`")
        return found


class _Passes(ast.NodeTransformer):
    """Makes the body of each outermost loop over `items` a generator that stops after every statement it runs.

    shared: the names that all passes share."""

    def __init__(self, shared: Collection[str]) -> None:
        self.inside, self.shared = False, sorted(shared)

    def _passed(self, node: ast.For) -> list[ast.stmt]:
        """An outermost loop as a function of the place of a pass, and a call that runs it for each place.

        The body stands in a loop of one trip, which a `continue` of the pass ends."""
        self.inside = True
        once = ast.For(ast.Name("_", ast.Store()), ast.Constant("_"), node.body, [])
        self.generic_visit(once)
        self.inside = False
        own = [ast.Nonlocal(self.shared)] if self.shared else []
        place = ast.Assign([node.target], ast.Name("_at", ast.Load()))
        function = ast.FunctionDef("_pass", ast.arguments(args=[ast.arg("_at")]), [*own, place, once])
        return [function, ast.Expr(ast.Call(ast.Name("_run", ast.Load()), [ast.Name("_pass", ast.Load()), node.iter]))]

    def generic_visit(self, node: ast.AST) -> ast.AST:
        super().generic_visit(node)
        if self.inside and isinstance(node, ast.For | ast.If | ast.While):
            node.body, node.orelse = _stopping(node.body), _stopping(node.orelse)
        return node

    def visit_For(self, node: ast.For) -> ast.AST | list[ast.stmt]:
        match node.iter:
            case ast.Call(func=ast.Name(id="items"), keywords=keywords):
                names = len(node.target.elts) if isinstance(node.target, ast.Tuple) else 1
                keywords.append(ast.keyword("names", ast.Constant(names)))
                return self.generic_visit(node) if self.inside else self._passed(node)
        return self.generic_visit(node)


math = _Math()


def _stopping(body: list[ast.stmt]) -> list[ast.stmt]:
    """`body` with a stop, where other passes may run, before it and after each assignment."""
    stop = ast.Expr(ast.Yield())
    after = [(each, stop) if isinstance(each, ast.Assign | ast.AugAssign) else (each,) for each in body]
    return [stop, *(each for part in after for each in part)] if body else []


def items(*counts: int | Array, names: int) -> Places:
    """The passes of a loop over `items`: the rows of a matrix for one name, its elements for two."""
    extents = [n for each in counts for n in (each.shape[:names] if isinstance(each, np.ndarray) else (int(each),))]
    return range(extents[0]) if names == 1 else product(*map(range, extents[:names]))


def in_order(made: Pass, places: Places) -> None:
    """Run each pass to its end before the next starts."""
    for place in places:
        list(made(place))


def in_step(made: Pass, places: Places) -> None:
    """Run the first statement of every pass, then the second of every pass, and so on."""
    left = [made(place) for place in places]
    while left:
        left = [each for each in left if next(each, left) is None]


def reversed_order(made: Pass, places: Places) -> None:
    """Run each pass to its end, the last one first."""
    in_order(made, [*places][::-1])


def shuffled(made: Pass, places: Places) -> None:
    """Run the statements of the passes mixed at random."""
    left, chance = [made(place) for place in places], random.Random(0)
    while left:
        chance.shuffle(left)
        left = [each for each in left if next(each, left) is None]


def answer(computation: Computation, body: str, size: Size, order: str) -> Array:
    """What a program stores into `out` when the passes of its loops run in `order`."""
    operands = computation.inputs(size)
    counts = np.int32 if computation.alone else np.int64
    shape, kind = computation.answer(operands).shape, counts if computation.result == "i32" else np.float64
    shared: set[str] = set()
    while True:
        text = ast.unparse(ast.fix_missing_locations(_Passes(shared).visit(ast.parse(body))))
        program = debug.from_text(computation.source(text, "program", HEAD.format(order=order))).program
        out = np.zeros(shape, dtype=kind)
        try:
            program(*exact(operands), out)
        except UnboundLocalError as error:
            if shared.issuperset(found := NAMED.findall(str(error))[:1]):
                raise
            shared.update(found)
        else:
            return out


def expected(computation: Computation, body: str, size: Size) -> Array:
    """What a program has to store into `out`: the reference, or Python's answer where it stands alone."""
    if computation.alone:
        return answer(computation, body, size, ORDERS[0])
    return computation.answer(computation.inputs(size))


def disputes(computation: Computation, body: str) -> str | None:
    """Why a program does not mean what its computation asks for; None where it does.

    Its passes run in every order at the first size, and one after another at the others."""
    first, *others = computation.small()
    trials = [*((first, order) for order in ORDERS), *((size, ORDERS[0]) for size in others)]
    return next((why for size, order in trials if (why := _dispute(computation, body, size, order))), None)


def _dispute(computation: Computation, body: str, size: Size, order: str) -> str | None:
    """What is wrong with a program at one size when its passes run in `order`."""
    try:
        found = answer(computation, body, size, order)
    except (IndexError, NameError, ValueError) as error:
        return f"Python refuses it: {error}"
    if np.allclose(found, expected(computation, body, size), rtol=1e-5, atol=1e-5, equal_nan=True):
        return None
    return f"another answer with the passes {order.replace('_', ' ')}"
