import ast
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence

from ..._internals import delegation
from ...errors import CaptureError
from ...frontend.iteration import items
from ...frontend.tensor import Tensor
from ..comprehension import substituted
from ..constants import REDUCTIONS, SHORT
from ..ir import TensorType
from ..loop_exits import exits
from ..source import Module, slice_args
from .flow import bound_by, exposed, is_read, names, nodes_of
from .places import call, expression, located

FACTS = frozenset({"dtype", "shape"})
FOLDS = frozenset({"abs", "all", "any", "len", "max", "min", "range", "round", "sum"})
KNOWN = (
    *(ast.AnnAssign, ast.Assign, ast.AugAssign, ast.Expr, ast.For, ast.If, ast.Return, ast.While),
    *(ast.BinOp, ast.BoolOp, ast.Compare, ast.GeneratorExp, ast.IfExp, ast.Name, ast.Subscript, ast.Tuple, ast.UnaryOp),
    *(ast.Slice, ast.boolop, ast.cmpop, ast.comprehension, ast.expr_context, ast.keyword, ast.operator, ast.unaryop),
)
PURE = ("krn.math", "krn.types")


def _accesses(nodes: Iterable[ast.AST]) -> Iterator[tuple[str, list[ast.expr], bool]]:
    """Each named array that `nodes` index: its name, the index of each axis, and whether they store it."""
    for node in nodes:
        match node:
            case ast.Subscript(value=ast.Name(id=name), slice=index, ctx=context):
                yield name, slice_args(index), isinstance(context, ast.Store)


def _computes(function: ast.expr, module: Module) -> bool:
    """Whether a call of `function` only computes.

    That is a cast, a fold, a function of `krn.math`, a method of a value, or a function of the program that calls
    nothing else."""
    found = module.sketch(function)
    if found is not None and str(getattr(found, "__module__", "")).startswith(PURE):
        return True
    match function:
        case ast.Attribute(attr=name) if found is None:
            return name in REDUCTIONS | {"neg", "to"} or delegation.delegate_target(Tensor, name) is not None
        case ast.Name(id=name) if (helper := module.lookup(name)) is not None:
            return all(_is_known(node, helper[0], ()) for node in nodes_of(helper[1].body))
    return isinstance(function, ast.Name) and found is None and function.id in FOLDS


def _is_known(node: ast.AST, module: Module, written: Collection[str]) -> bool:
    """Whether a node only computes numbers or stores them into elements of the arrays `written`."""
    match node:
        case ast.Attribute(attr=name):
            return name in FACTS or _computes(node, module)
        case ast.Call(func=function, args=arguments):
            whole = any(isinstance(each, ast.Name) and each.id in written for each in arguments)
            return ast.unparse(function) == "len" or (not whole and _computes(function, module))
        case ast.Constant(value=value):
            return value is not Ellipsis
        case ast.Subscript(value=array, ctx=ast.Store()):
            return isinstance(array, ast.Name) and array.id in written
    return isinstance(node, KNOWN)


def _moves(index: ast.expr, place: str, avoid: Collection[str]) -> bool:
    """Whether `index` moves with `place`: the place, or a sum or difference with a free other side.

    The other side names nothing of `avoid`."""
    match index:
        case ast.Name(id=name):
            return name == place
        case ast.BinOp(left=left, op=ast.Add() | ast.Sub(), right=right):
            return any(
                _moves(one, place, avoid) and names(other, ast.Load).isdisjoint(avoid)
                for one, other in ((left, right), (right, left))
            )
    return False


def runs_items(statement: ast.stmt, module: Module) -> bool:
    """Whether a statement is a loop over `items`, whose passes run at the same time."""
    match statement:
        case ast.For(iter=ast.Call(func=over)):
            return module.sketch(over) is items
    return False


class ItemLoops:
    """The loops over `items` of a kernel in the shape that its threads run best.

    `items` gives each of its passes a thread, which runs a loop inside it alone, however long: `joined` makes the two
    loops one where their passes may run in any order. Neighbouring threads take neighbouring passes of the last axis:
    `ordered` puts there the axis along which most accesses go through memory. `arrays` are the kernel's tensors and
    `allocated` the names of those it returns."""

    @staticmethod
    def _are_apart(nodes: Sequence[ast.AST], places: Collection[str]) -> bool:
        """Whether passes at other `places` take other elements of each array that `nodes` store into.

        They do where every access of the array moves with each place in the same axis, with the same index text."""
        avoid = {*places, *(name for node in nodes for name in bound_by(node))}
        reached = [*_accesses(nodes)]
        stored = {name for name, _, stores in reached if stores}
        moved = [
            {
                (name, *((axis, ast.unparse(each)) for axis, each in enumerate(at) if _moves(each, place, avoid)))
                for name, at, _ in reached
                if name in stored
            }
            for place in places
        ]
        return all(len(spots) == len(stored) and all(len(spot) > 1 for spot in spots) for spots in moved)

    @staticmethod
    def _over(
        loop: ast.For, header: ast.Call, places: list[ast.expr], counts: list[ast.expr], body: list[ast.stmt]
    ) -> ast.For:
        """`loop` with other `places` over other `counts`, one for each axis."""
        target = ast.copy_location(ast.Tuple(places, ast.Store()), loop.target)
        header = ast.copy_location(ast.Call(header.func, counts, []), header)
        return ast.fix_missing_locations(ast.copy_location(ast.For(target, header, body, loop.orelse), loop))

    def __init__(self, module: Module, arrays: Mapping[str, TensorType], allocated: Iterable[str]) -> None:
        self.module, self.arrays, self.written = module, arrays, {*arrays, *allocated}

    def _is_cheap(self, statement: ast.stmt) -> bool:
        """Whether a statement before the inner loop may run again for each element.

        It names a number, computed without going over an axis or calling a function of the program, which may."""
        if not isinstance(statement, ast.Assign) or not isinstance(statement.targets[0], ast.Name):
            return False
        nodes = [*ast.walk(statement.value)]
        if any(name not in self.arrays or len(at) < self.arrays[name].rank for name, at, _ in _accesses(nodes)):
            return False
        called = [each.func for each in nodes if isinstance(each, ast.Call)]
        folds = any(isinstance(each, ast.Attribute) and each.attr in REDUCTIONS for each in called)
        helped = any(isinstance(each, ast.Name) and self.module.lookup(each.id) is not None for each in called)
        return not (folds or helped or any(isinstance(each, ast.GeneratorExp | ast.Slice) for each in nodes))

    def _is_one_loop(self, outer: ast.expr, before: list[ast.stmt], inner: ast.For, rest: Sequence[ast.stmt]) -> bool:
        """Whether each pass of `inner`, after the statements `before`, can be a pass of the loop around it."""
        match inner:
            case ast.For(iter=ast.Call(func=along, args=[length]), body=body, orelse=[]):
                places = names(outer) | names(inner.target)
                kept = places.union(*map(bound_by, nodes_of([*before, *body])))
                if exposed(rest, set()) & kept or not self._is_settled(length, kept):
                    return False
                if runs_items(inner, self.module):
                    return not before
                short = isinstance(length, ast.Constant) and isinstance(length.value, int) and length.value <= SHORT
                ranges = isinstance(along, ast.Name) and along.id == "range" and not short
                return ranges and all(map(self._is_cheap, before)) and self._is_unordered(before, body, places)
        return False

    def _is_settled(self, count: ast.expr, kept: Collection[str]) -> bool:
        """Whether a count reads no element of an array and no name of `kept`, which its loop binds."""
        elements = any(name in self.written for name, *_ in _accesses(ast.walk(count)))
        return not elements and names(count).isdisjoint(kept)

    def _is_unordered(self, before: list[ast.stmt], body: list[ast.stmt], places: set[str]) -> bool:
        """Whether the passes may run in any order, one for each choice of `places`.

        Each then runs `before` and `body`, though `before` ran once for all the passes of the inner loop. A name that
        is indexed and is no array of the kernel may be another name of one, which the places do not show."""
        nodes = nodes_of([*before, *body])
        again = set().union(*map(bound_by, nodes_of(body)))
        kept = again.union(*map(bound_by, before))
        carried = (exposed(before, {*places}) & kept) | (exposed(body, {*places}) & again)
        known = all(_is_known(node, self.module, self.written) for node in nodes)
        given = {name for name, *_ in _accesses(nodes)} - self.written - kept
        named = all(self.module.sketch(ast.Name(name, ast.Load())) is not None for name in given)
        return known and named and self._are_apart(nodes, places) and not carried and not kept & places

    def _joins(self, name: str, statement: ast.stmt) -> bool:
        """Whether a statement after a loop takes a thread's own total only where the threads are joined."""
        joined: list[ast.AST] = []
        for each in ast.walk(statement):
            match each:
                case ast.AugAssign(target=ast.Subscript(), value=ast.Name() as value):
                    joined.append(value)
                case ast.Call(func=function, args=args) if (found := self.module.sketch(function)) is not None:
                    if not str(getattr(found, "__module__", "")).startswith(PURE):
                        joined += [inner for argument in args for inner in ast.walk(argument)]
        return not any(
            isinstance(each, ast.Name) and each.id == name and isinstance(each.ctx, ast.Load) and each not in joined
            for each in ast.walk(statement)
        )

    def _refuse_breaks(self, body: Sequence[ast.stmt]) -> None:
        """Refuse a `break` in the body of a loop over `items`."""
        for each in exits(body):
            if isinstance(each, ast.Break):
                raise CaptureError(
                    self.module.span(each),
                    "`break` ends a loop, and the passes of a loop over `items` run at the same time, so the "
                    "ones after this pass have run. Instead: put what a pass does under an `if`, or loop with "
                    "`range`, which keeps the order",
                )

    def followed(
        self, body: Sequence[ast.stmt], after: Sequence[ast.stmt] = ()
    ) -> Iterator[tuple[ast.stmt, list[ast.stmt]]]:
        """Each statement with what follows it, those inside plain loops and branches too."""
        for place, statement in enumerate(body, 1):
            rest = [*body[place:], *after]
            yield statement, rest
            if isinstance(statement, ast.For | ast.If) and not runs_items(statement, self.module):
                yield from self.followed(statement.body, rest)
                yield from self.followed(statement.orelse, rest)

    def joined(self, statement: ast.stmt, rest: Sequence[ast.stmt]) -> ast.stmt:
        """`statement` with its inner loop taken in, or as it is; `rest` is what follows it in the kernel."""
        match statement:
            case ast.For(
                target=ast.Name() | ast.Tuple() as outer,
                iter=ast.Call(args=rows, keywords=[]) as header,
                body=[*before, ast.For(target=ast.Name(), iter=ast.Call(args=[length], keywords=[])) as inner],
                orelse=[],
            ) if runs_items(statement, self.module) and self._is_one_loop(outer, before, inner, rest):
                places = [*slice_args(outer), inner.target]
                counts = [
                    located(expression(f"{ast.unparse(each)}.shape[0]"), each)
                    if isinstance(each, ast.Name) and each.id in self.written
                    else each
                    for each in (*rows, length)
                ]
                return self.joined(self._over(statement, header, places, counts, [*before, *inner.body]), rest)
        return statement

    def ordered(self, statement: ast.stmt) -> ast.stmt:
        """`statement`, a loop over several axes with the axis last that most accesses name last, or as it is."""
        match statement:
            case ast.For(target=ast.Tuple(elts=places), iter=ast.Call(args=counts) as header) if runs_items(
                statement, self.module
            ) and len(places) == len(counts):
                read = [(name, at) for name, at, _ in _accesses(ast.walk(statement)) if name in self.written]
                along = {(name, *map(ast.unparse, at)): names(at[-1]) for name, at in read}
                last = Counter(name for found in along.values() for name in found)
                lead = max(range(len(places)), key=lambda axis: (last[ast.unparse(places[axis])], axis))
                if lead < len(places) - 1:
                    turned = sorted(range(len(places)), key=lambda axis: axis == lead)
                    axes = [places[axis] for axis in turned], [counts[axis] for axis in turned]
                    return self._over(statement, header, *axes, statement.body)
        return statement

    def parallel(self, statement: ast.stmt, rest: Sequence[ast.stmt]) -> ast.stmt:
        """`statement`, a `range` loop whose passes may run in any order, as the loop over `items` that it is.

        rest: what follows it in the kernel, which may need a name that the loop assigns."""
        match statement:
            case ast.For(
                target=ast.Name(id=index) as target,
                iter=ast.Call(func=ast.Name(id="range"), args=[*lower, count], keywords=[]),
                body=body,
                orelse=[],
            ) if len(lower) < 2 and self.module.lookup("range") is None:
                kept = {index}.union(*map(bound_by, nodes_of(body)))
                stores = any(stored for _, _, stored in _accesses(nodes_of(body)))
                settled = all(self._is_settled(each, kept) for each in (*lower, count))
                if not (stores and settled) or exposed(rest, set()) & kept:
                    return statement
                if not self._is_unordered([], body, {index}):
                    return statement
                for start in lower:
                    body = [substituted(each, {index: ast.BinOp(target, ast.Add(), start)}) for each in body]
                    count = ast.BinOp(count, ast.Sub(), start)
                loop = ast.For(target, call(items.__name__, count), body, [])
                return ast.fix_missing_locations(ast.copy_location(loop, statement))
        return statement

    def refuse_carried(self, statement: ast.stmt, rest: Sequence[ast.stmt]) -> None:
        """Refuse a value that a loop over `items` hands from one pass to the next, which run at once.

        A total that each thread keeps to itself may only go into an element that all add to, `out[0] += total`, or to
        a function that joins the threads, as `atomic.add` does."""
        if not isinstance(statement, ast.For) or not runs_items(statement, self.module):
            return
        self._refuse_breaks(statement.body)
        bound = set().union(*map(bound_by, nodes_of(statement.body)))
        for name in sorted(exposed(statement.body, names(statement.target)) & bound):
            if is_read(name, statement.body) or not all(self._joins(name, each) for each in rest):
                raise CaptureError(
                    self.module.span(statement),
                    f"`{name}` goes from one pass of a loop over `items` to the next, and the passes run at the same "
                    "time. Instead: `x.cumsum()` is a running total, `out[0] += x[i]` adds up every pass, and a "
                    "`range` loop keeps the order",
                )
