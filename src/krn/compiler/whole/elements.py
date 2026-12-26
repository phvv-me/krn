import ast
import copy
from collections.abc import Iterable, Iterator, Mapping, Sequence

from ..._internals import delegation
from ...errors import CaptureError
from ...frontend.tensor import Tensor
from ..constants import LOAD, PRIVATE, REDUCTIONS
from ..dtypes import Kind
from ..ir import TensorType
from .constants import NARROW, ONE, REFUSED_VIEW, SCANS
from .places import Window, binary, call, integer, is_row
from .shapes import Reduced, Shapes, takes_numbers

HELD = "_held"
INNER = "_in"
LOOPED = frozenset({"max", "mean", "min", "sum"})
METHODS = frozenset({"clip", "neg", "to"})
REPEATED = "`{}` would be computed again for every element around it: store it in an array of its own first"


def _free(node: ast.AST) -> set[str]:
    """The names that an expression reads from around it, not those that its own loops count with."""
    counted = [each.target for each in ast.walk(node) if isinstance(each, ast.comprehension)]
    return {each.id for each in ast.walk(node) if isinstance(each, ast.Name)} - {ast.unparse(each) for each in counted}


def _inner(places: Iterable[ast.expr | None]) -> set[str]:
    """The indexes of the loops of a reduction around it that `places` read."""
    return {name for place in places if place for name in _free(place) if name.startswith(INNER)}


def source_places[P](reduced: Reduced, rank: int, index: Sequence[ast.expr], folded: P) -> list[ast.expr | P]:
    """The places on the `rank` axes of what a reduction folds for its element at `index`."""
    _, axes, keeps = reduced
    given = iter(each for axis, each in enumerate(index) if not keeps or axis not in axes)
    return [folded if axis in axes else next(given) for axis in range(rank)]


class Elements(Shapes):
    """What one element of an expression over whole arrays computes, or a row of elements along one axis.

    A reduction inside an expression gets a name in `held`, so that a loop computes it once and not for each element.
    `beside` says that other work shares the launch, where only a row folds and not a whole array by its name."""

    @staticmethod
    def _along(taken: ast.Slice, extent: ast.expr, place: ast.expr) -> ast.expr:
        """Where a slice of an axis of `extent` reads the element or the row `place` of what it takes."""
        if ast.unparse(taken) == ":":
            return place
        if not is_row(place):
            return Window.of(taken, extent).place(place)
        if ast.unparse(place) != ":":
            raise CaptureError(None, REFUSED_VIEW.format(ast.unparse(taken)))
        return copy.deepcopy(taken)

    @staticmethod
    def _lines(extents: Sequence[ast.expr], index: Sequence[ast.expr]) -> list[ast.expr]:
        """The places of `index` on axes of `extents`, which line up with the last ones and stretch from 1.

        Among several rows an extent of 1 stays an axis, so that they line up."""
        own, alone = index[len(index) - len(extents) :], sum(map(is_row, index)) < 2
        return [
            ast.Constant(0) if ast.unparse(extent) == ONE and (alone or not is_row(place)) else place
            for extent, place in zip(extents, own, strict=True)
        ]

    def __init__(self, arrays: Mapping[str, TensorType], *, beside: bool = False) -> None:
        super().__init__(arrays)
        self.beside = beside
        self.held: dict[str, str] = {}

    def _arguments(self, node: ast.Call, index: Sequence[ast.expr]) -> tuple[list[ast.expr], list[ast.keyword]]:
        """The arguments of an elementwise call for one element."""
        named = [ast.keyword(each.arg, self.lined_up(each.value, index)) for each in node.keywords]
        return [self.lined_up(argument, index) for argument in node.args], named

    def _called(self, node: ast.expr, index: Sequence[ast.expr]) -> ast.expr:
        """The element of a reduction or of a function of one element, which may be a method."""
        match node:
            case ast.Call() if (reduced := self.reduced(node)) is not None:
                return self._reduction(node, reduced, index)
            case ast.Call(func=ast.Attribute(value=receiver, attr=name)) if name in SCANS and self.reads(receiver):
                return self._running(node, receiver, name, index)
            case ast.Call(func=ast.Attribute(value=receiver, attr=name)) if self.reads(receiver) and (
                name in METHODS or delegation.delegate_target(Tensor, name) is not None
            ):
                return self._method(node, receiver, name, index)
            case ast.Call() if takes_numbers(node):
                return ast.Call(copy.deepcopy(node.func), *self._arguments(node, index))
        raise CaptureError(
            None,
            f"an expression over whole arrays takes operators, the functions of one element and reductions along an "
            f"axis, not `{ast.unparse(node)}`: write the loop with `items` and store each element",
        )

    def _clipped(self, node: ast.Call, element: ast.expr, index: Sequence[ast.expr]) -> ast.expr:
        """`x.clip(low, high)` of one element, where either may be None or left out."""
        given = dict(zip(("min", "max"), node.args, strict=False))
        given |= {{"low": "min", "high": "max"}.get(str(each.arg), str(each.arg)): each.value for each in node.keywords}
        bounds = {name: self.lined_up(each, index) for name, each in given.items() if ast.unparse(each) != "None"}
        if {*bounds} == {"max", "min"}:
            return call(f"{PRIVATE}clip", element, bounds["min"], bounds["max"])
        for name, bound in bounds.items():
            beyond = ast.Compare(element, [ast.Lt() if name == "min" else ast.Gt()], [bound])
            element = ast.IfExp(beyond, bound, element)
        return element

    def _computed(self, node: ast.expr, index: Sequence[ast.expr]) -> ast.expr:
        """The element of what an expression computes, and does not only view."""
        match node:
            case ast.BinOp(left=left, op=ast.MatMult(), right=right):
                return self._product(left, right, index)
            case ast.BinOp(left=left, op=made, right=right):
                return ast.BinOp(self.lined_up(left, index), made, self.lined_up(right, index))
            case ast.Compare(left=left, ops=[order], comparators=[right]):
                return ast.Compare(self.lined_up(left, index), [order], [self.lined_up(right, index)])
            case ast.UnaryOp(op=made, operand=inner):
                element = self.lined_up(inner, index)
                return element if isinstance(made, ast.UAdd) else ast.UnaryOp(made, element)
        return self._called(node, index)

    def _folded(self, source: ast.expr, name: str, places: Sequence[ast.expr | None]) -> ast.expr:
        """The reduction `name` of a row of `source`, or loops where the row's elements are folds themselves."""
        if name in LOOPED and (_inner(places) or places.count(None) > 1):
            return self._looped(source, name, places)
        tried = Elements(self.arrays, beside=self.beside)
        tried.held |= self.held
        try:
            row = tried.at(source, [each or ast.Slice() for each in places])
        except CaptureError:
            if name not in LOOPED:
                raise
            return self._looped(source, name, places)
        self.held = tried.held
        return call(ast.Attribute(self._summand(source, name, row), name, LOAD))

    def _folds(self, source: ast.expr, name: str) -> bool:
        """Whether the launch folds a whole array by its name, in a type that gives what NumPy does."""
        if self.beside or not isinstance(source, ast.Name):
            return False
        dtype = self.arrays[source.id].dtype
        return dtype.is_float or not (name == "mean" or (name == "sum" and dtype.bits < NARROW))

    def _looped(self, source: ast.expr, name: str, places: Sequence[ast.expr | None]) -> ast.expr:
        """The reduction `name` of `source` as loops over its axes that have no place yet."""
        extents, depth = self.extents(source), len(_inner(places))
        free = [axis for axis, place in enumerate(places) if place is None]
        loops = {axis: f"{INNER}{depth + at}" for at, axis in enumerate(free)}
        around = [place or ast.Name(loops[axis], LOAD) for axis, place in enumerate(places)]
        clauses = [
            ast.comprehension(ast.Name(inner, ast.Store()), call("range", extents[axis]), [], 0)
            for axis, inner in loops.items()
        ]
        element = self._summand(source, name, self.at(source, around))
        folded = call("sum" if name == "mean" else name, ast.GeneratorExp(element, clauses))
        for axis in loops if name == "mean" else ():
            folded = ast.BinOp(folded, ast.Div(), extents[axis])
        return folded

    def _method(self, node: ast.Call, receiver: ast.expr, name: str, index: Sequence[ast.expr]) -> ast.expr:
        """The element of the method `name` of `receiver`."""
        if name == "clip":
            return self._clipped(node, self.lined_up(receiver, index), index)
        arguments, keywords = self._arguments(node, index)
        operand = self.lined_up(receiver, index)
        if name == "neg":
            return ast.UnaryOp(ast.USub(), operand)
        if name == "to":
            return ast.Call(ast.Attribute(operand, name, LOAD), arguments, keywords)
        return ast.Call(ast.Name(PRIVATE + name, LOAD), [operand, *arguments], keywords)

    def _picked(self, taken: ast.expr, extent: ast.expr, index: Sequence[ast.expr], *, moved: bool) -> ast.expr:
        """The place that a subscript takes of an axis, which an array may hold for the element at `index`.

        A place below 0 counts from the end. The access itself sees to one that is not `moved` along its array."""
        if (own := integer(taken)) is not None:
            return copy.deepcopy(taken) if own >= 0 else binary(extent, ast.Sub(), ast.Constant(-own))
        if any(map(is_row, index)):
            raise CaptureError(None, REFUSED_VIEW.format(ast.unparse(taken)))
        gathers = self.gathers(taken)
        place = self.at(taken, self._lines(self.extents(taken), index)) if gathers else copy.deepcopy(taken)
        kinds = {self.arrays[name].dtype.kind for name in self.sources(taken, places=False)}
        if kinds == {Kind.UINT} or not (gathers or moved):
            return place
        counted = ast.Compare(place, [ast.GtE()], [ast.Constant(0)])
        return ast.IfExp(counted, place, ast.BinOp(place, ast.Add(), extent))

    def _places(self, node: ast.Subscript, index: Sequence[ast.expr]) -> Iterator[ast.expr]:
        """Where a view reads each axis of its source for the element at `index`; a new axis reads nothing."""
        view = self.view(node)
        after = view.at + len(view.gathered)
        together, rest = index[view.at : after], iter([*index[: view.at], *index[after:]])
        moved = self.shifts(node.value)
        for taken, extent in view.picks:
            if extent is None:
                if is_row(next(rest)) and sum(map(is_row, index)) > 1:
                    raise CaptureError(None, REFUSED_VIEW.format("None"))
            elif isinstance(taken, ast.Slice):
                yield self._along(taken, extent, next(rest))
            else:
                yield self._picked(taken, extent, together, moved=moved)

    def _product(self, left: ast.expr, right: ast.expr, index: Sequence[ast.expr]) -> ast.expr:
        """The element of a product in an expression: a row times a column, whose axes before those stretch."""
        rows, columns = self.extents(left), self.extents(right)
        before = len(index) - (len(rows) > 1) - (len(columns) > 1)
        after = before + (len(rows) > 1)
        parts = [each for side in (left, right) for each in ast.walk(side) if isinstance(each, ast.BinOp | ast.Call)]
        computed = any(self.moves(each) or self.reduced(each) is not None for each in parts)
        if computed or any(map(is_row, index[:before])):
            raise CaptureError(
                None,
                f"`{ast.unparse(ast.BinOp(left, ast.MatMult(), right))}` multiplies by a product or a reduction, which "
                "would be computed again for each element: store that factor in an array of its own first",
            )
        row = [*self._lines(rows[:-2], index[:before]), *index[before:after], ast.Slice()]
        column = [*self._lines(columns[:-2], index[:before]), ast.Slice(), *index[after:]]
        return ast.BinOp(self.at(left, row), ast.MatMult(), self.at(right, column))

    def _reduction(self, node: ast.Call, reduced: Reduced, index: Sequence[ast.expr]) -> ast.expr:
        """The element of a reduction, for which it folds what lies along its axes."""
        source, axes, _ = reduced
        name, extents = ast.unparse(node.func).rpartition(".")[2], self.extents(source)
        if len(axes) == len(extents) and self._folds(source, name):
            return call(ast.Attribute(source, name, LOAD))
        places = source_places(reduced, len(extents), index, None)
        places = [ast.Constant(0) if ast.unparse(each) == ONE else at for each, at in zip(extents, places, strict=True)]
        if any(each is not None and is_row(each) for each in places):
            raise CaptureError(None, REPEATED.format(ast.unparse(node)))
        if None not in places:
            element = self.at(source, [each for each in places if each])
            return self._summand(source, name, element) if name in LOOPED else ast.Constant(0)
        if name not in LOOPED and places.count(None) > 1:
            raise CaptureError(None, f"`{ast.unparse(node)}` finds a place along one axis: name it, as `axis=1`")
        return self._folded(source, name, places)

    def _running(self, node: ast.Call, receiver: ast.expr, name: str, index: Sequence[ast.expr]) -> ast.expr:
        """The running total `name` of a whole row of `receiver`."""
        if ast.unparse(index[self.scanned(node) or -1]) != ":":
            raise CaptureError(
                None,
                f"`{ast.unparse(node)}` is a running total of whole rows, and a kernel takes no part of it: "
                "store it in an array of its own first",
            )
        return call(ast.Attribute(self._summand(receiver, "sum", self.at(receiver, index)), name, LOAD))

    def _summand(self, source: ast.expr, name: str, element: ast.expr) -> ast.expr:
        """What an element of `source` gives a reduction: a float to a mean, 32 bits of an integer to a sum."""
        if name == "mean" and not self.is_real(source):
            return ast.BinOp(element, ast.Mult(), ast.Constant(1.0))
        kinds = [self.arrays[each].dtype for each in self.sources(source, places=False)]
        narrow = all(each.is_int and each.bits < NARROW for each in kinds)
        if name == "sum" and narrow and not isinstance(source, ast.Compare):
            return call(ast.Attribute(element, "to", LOAD), ast.Name(f"{PRIVATE}i32", LOAD))
        return element

    def at(self, node: ast.expr, index: Sequence[ast.expr]) -> ast.expr:
        """The element of `node` at `index`, one expression an axis; what reads no array stays as written."""
        match node:
            case _ if not self.reads(node):
                return copy.deepcopy(node)
            case ast.Name():
                return ast.Subscript(node, index[0] if len(index) == 1 else ast.Tuple([*index], LOAD), LOAD)
            case ast.Attribute(value=source, attr="T"):
                turned = self.at(source, index[::-1])
                return ast.Attribute(turned, "T", LOAD) if sum(map(is_row, index)) > 1 else turned
            case ast.Subscript(value=source):
                return self.at(source, [*self._places(node, index)])
        return self._computed(node, index)

    def is_number(self, node: ast.expr) -> bool:
        """Whether `node` is one number for which arrays are taken whole, as `(x * y).sum()`.

        The fold of one array alone, `x.sum()`, and those of its rows are numbers that a kernel reads by itself."""
        if not self.is_whole(node) or self.extents(node):
            return False
        alone: list[ast.AST] = []
        for each in ast.walk(node):
            match each:
                case ast.Subscript(value=ast.Subscript() | ast.Attribute(attr="T")):
                    return True
                case ast.Subscript(value=source) | ast.Attribute(value=source, attr="shape" | "dtype"):
                    alone.append(source)
                case ast.Call(func=ast.Attribute(value=ast.Name() as source, attr=name), args=[], keywords=[]):
                    alone += [source] if name in REDUCTIONS and self.reads(source) and self._folds(source, name) else []
                case ast.Call() if (reduced := self.reduced(each)) is not None and len(reduced[1]) > 1:
                    return True
        named = [each for each in ast.walk(node) if isinstance(each, ast.Name) and each.id in self.arrays]
        return any(each not in alone for each in named)

    def lined_up(self, node: ast.expr, index: Sequence[ast.expr]) -> ast.expr:
        """The element of an operand, whose axes line up with the last of `index`; a reduction gets a name."""
        element = self.at(node, self._lines(self.extents(node), index))
        if not self.reads(node) or self.reduced(node) is None:
            return element
        if not _inner([element]) & _inner(index):
            return ast.Name(self.held.setdefault(ast.unparse(element), f"{HELD}{len(self.held)}"), LOAD)
        around = {each.id for place in index for each in ast.walk(place) if isinstance(each, ast.Name)}
        if around <= _free(element):
            return element
        raise CaptureError(None, REPEATED.format(ast.unparse(node)))
