import ast
from collections.abc import Iterator, Mapping
from itertools import zip_longest

from ..._internals import delegation
from ..._internals.dataclass import value
from ...errors import CaptureError
from ...frontend.tensor import Tensor
from ..constants import REDUCTIONS
from ..ir import TensorType
from .constants import NARROW, ONE, SAME, SCANS
from .places import Window, axes_of, call, expression, integer, is_literal, is_new

type Extents = tuple[ast.expr, ...]
type Reduced = tuple[ast.expr, tuple[int, ...], bool]


def _operands(node: ast.expr) -> list[ast.expr]:
    """The operands of an operator or a call, a method's receiver and the values of keywords included."""
    match node:
        case ast.Call(func=function, args=args, keywords=keywords):
            receiver = [function.value] if isinstance(function, ast.Attribute) else []
            return [*receiver, *args, *(each.value for each in keywords)]
    return [child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)]


def _stretched(*given: Extents) -> Extents:
    """The extents of arrays together, whose axes line up from the last, where 1 gives way to another."""
    lined = zip_longest(*(each[::-1] for each in given), fillvalue=ast.Constant(1))
    return tuple(next((each for each in axis if ast.unparse(each) != ONE), ast.Constant(1)) for axis in lined)[::-1]


def pairs(whole: Extents, *given: Extents) -> Iterator[tuple[ast.expr, ast.expr]]:
    """The extents of `given` arrays beside those of `whole`, which they stretch to, where these differ."""
    for each in given:
        for one, other in zip(whole[::-1], each[::-1], strict=False):
            if ast.unparse(other) not in {ONE, ast.unparse(one)}:
                yield one, other


def takes_numbers(node: ast.Call) -> bool:
    """Whether a call takes numbers: `where`, `min` or `max` of several, or an elementwise function."""
    function = node.func
    name = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
    if name in {"max", "min"}:
        return len(node.args) > 1
    return name == "where" or delegation.delegate_target(Tensor, name) is not None


@value
class View:
    """What a subscript takes: the pick and the extent of each axis of its source, None the extent of a new one.

    gathered: the extents of what the arrays of places in it pick together, which stand at the axis `at`."""

    picks: tuple[tuple[ast.expr, ast.expr | None], ...]
    gathered: Extents
    at: int


class Shapes:
    """The arrays that an expression over whole arrays reads, its element type and the extent of each axis."""

    def __init__(self, arrays: Mapping[str, TensorType]) -> None:
        self.arrays = arrays

    def _made_extents(self, node: ast.expr) -> Extents:
        """The extents of what an expression makes: a product, a reduction, or each element of its operands."""
        match node:
            case ast.BinOp(left=left, op=ast.MatMult(), right=right):
                rows, columns = self.extents(left), self.extents(right)
                return (*_stretched(rows[:-2], columns[:-2]), *rows[-2:-1], *(columns[-1:] if len(columns) > 1 else ()))
            case ast.Call() if (reduced := self.reduced(node)) is not None:
                source, axes, keeps = reduced
                extents = [ast.Constant(1) if at in axes else each for at, each in enumerate(self.extents(source))]
                return tuple(each for at, each in enumerate(extents) if keeps or at not in axes)
        return _stretched(*map(self.extents, _operands(node)))

    def _product_pairs(self, node: ast.BinOp) -> Iterator[tuple[ast.expr, ast.expr]]:
        """The extents that a matrix product needs to be the same: those it sums over or stretches."""
        rows, columns = self.extents(node.left), self.extents(node.right)
        if not (rows and columns):
            side = ast.unparse(node.right if rows else node.left)
            message = f"`{ast.unparse(node)}` is a matrix product, and `{side}` is no array"
            raise CaptureError(None, f"{message}: write `*` to multiply by a number")
        yield rows[-1], columns[max(0, len(columns) - 2)]
        yield from pairs(_stretched(rows[:-2], columns[:-2]), rows[:-2], columns[:-2])

    def _view_pairs(self, node: ast.Subscript) -> Iterator[tuple[ast.expr, ast.expr]]:
        """The extents that a subscript needs to be the same, so that its windows and its places are in reach."""
        view = self.view(node)
        yield from pairs(view.gathered, *(self.extents(taken) for taken, _ in view.picks if self.gathers(taken)))
        for taken, extent in view.picks:
            if extent and isinstance(taken, ast.Slice):
                window = Window.of(taken, extent)
                yield window.count, window.held
            elif extent and (place := integer(taken)) is not None:
                least = ast.Constant(max(place + 1, -place))
                yield least, call("min", least, extent)

    def dtype(self, node: ast.expr) -> str | None:
        """The type of the elements of `node` as source, None where the first store gives it."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            return ast.unparse(node.args[0])
        kinds = {self.arrays[name].dtype for name in self.sources(node, places=False)}
        called = {each.attr for each in ast.walk(node) if isinstance(each, ast.Attribute)}
        if len(kinds) != 1 or (kind := next(iter(kinds))).is_float != self.is_real(node):
            return None
        if kind.is_int and (self.is_test(node) or (kind.bits < NARROW and called & {"sum", *SCANS})):
            return None
        return f"{next(self.sources(node, places=False))}.dtype"

    def extents(self, node: ast.expr) -> Extents:
        """The extent of each axis of `node`, none for a number."""
        match node:
            case _ if not self.reads(node):
                return ()
            case ast.Name(id=name):
                return tuple(expression(f"{name}.shape[{axis}]") for axis in range(self.arrays[name].rank))
            case ast.Attribute(value=source, attr="T"):
                return self.extents(source)[::-1]
            case ast.Subscript():
                view = self.view(node)
                kept: list[ast.expr] = [
                    Window.of(each, extent).count if extent and isinstance(each, ast.Slice) else ast.Constant(1)
                    for each, extent in view.picks
                    if extent is None or isinstance(each, ast.Slice)
                ]
                return (*kept[: view.at], *view.gathered, *kept[view.at :])
        return self._made_extents(node)

    def gathers(self, taken: ast.expr) -> bool:
        """Whether a subscript takes the places that an array holds, as `table[tokens]` does."""
        return not isinstance(taken, ast.Slice) and self.reads(taken) and bool(self.extents(taken))

    def is_real(self, node: ast.expr) -> bool:
        """Whether the elements of `node` are floats, whatever the arrays it reads hold."""
        match node:
            case ast.Constant(value=held):
                return isinstance(held, float)
            case ast.Name(id=name):
                return name in self.arrays and self.arrays[name].dtype.is_float
            case ast.Compare() | ast.Call(func=ast.Attribute(attr="argmax" | "argmin")):
                return False
            case ast.BinOp(op=ast.Div()) | ast.Call(func=ast.Attribute(attr="mean")):
                return True
            case ast.Subscript(value=source) | ast.Attribute(value=source, attr="T"):
                return self.is_real(source)
            case ast.Call(func=ast.Attribute(attr="to"), args=[dtype, *_]):
                return not ast.unparse(dtype).rpartition(".")[2].startswith(("i", "u"))
            case ast.Call(func=ast.Attribute(attr=name)) if name not in SAME | REDUCTIONS | SCANS:
                return True
        return any(map(self.is_real, _operands(node)))

    def is_test(self, node: ast.expr) -> bool:
        """Whether `node` is a comparison, or what `&`, `|`, `^` and `~` make of one."""
        match node:
            case ast.BinOp(op=ast.BitAnd() | ast.BitOr() | ast.BitXor(), left=left, right=right):
                return self.is_test(left) and self.is_test(right)
            case ast.UnaryOp(op=ast.Invert(), operand=source) | ast.Subscript(value=source):
                return self.is_test(source)
        return isinstance(node, ast.Compare)

    def is_whole(self, node: ast.expr) -> bool:
        """Whether `node` slices arrays in literals alone, and takes no tile that the kernel places."""
        picked = [each for each in ast.walk(node) if isinstance(each, ast.Subscript) and self.reads(each.value)]
        slices = [part for each in picked for part in axes_of(each.slice, 0) if isinstance(part, ast.Slice)]
        return all(map(is_literal, slices))

    def lined(self, node: ast.expr) -> Iterator[tuple[ast.expr, ast.expr]]:
        """The pairs of extents in `node` that have to be the same at a launch and are spelled another way."""
        for each in ast.walk(node):
            match each:
                case ast.expr() if not self.reads(each):
                    pass
                case ast.BinOp(op=ast.MatMult()):
                    yield from self._product_pairs(each)
                case ast.Subscript():
                    yield from self._view_pairs(each)
                case ast.BinOp() | ast.Compare() | ast.Call() if self.reduced(each) is None:
                    yield from pairs(self.extents(each), *map(self.extents, _operands(each)))

    def moves(self, node: ast.AST) -> bool:
        """Whether `node` reads an array at other places than the element it is for."""
        match node:
            case ast.Attribute(value=source, attr="T") | ast.Subscript(value=source):
                return self.reads(source)
        return isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult) and self.reads(node)

    def reads(self, node: ast.AST) -> bool:
        """Whether `node` reads elements of an array."""
        return next(self.sources(node), None) is not None

    def reduced(self, node: ast.expr) -> Reduced | None:
        """The source, axes and `keepdims` of a reduction of an array, None for any other expression.

        What has no axis here is a number, or a tile that the kernel places and folds itself."""
        match node:
            case ast.Call(func=ast.Attribute(value=source, attr=name)) if name in REDUCTIONS and self.extents(source):
                rank = len(self.extents(source))
                given = dict(zip(("axis", "keepdims"), node.args, strict=False))
                given |= {str(each.arg): each.value for each in node.keywords}
                try:
                    along, kept = (ast.literal_eval(given.pop(each, "None")) for each in ("axis", "keepdims"))
                except ValueError:
                    along, kept = rank, False
                axes = range(rank) if along is None else along if isinstance(along, tuple) else (along,)
                if given or any(each not in range(-rank, rank) for each in axes):
                    raise CaptureError(
                        None,
                        f"`{ast.unparse(node)}` reduces along `axis`, a literal among the {rank} axes of "
                        f"`{ast.unparse(source)}`, and may take `keepdims`",
                    )
                return source, tuple(sorted(each % rank for each in axes)), bool(kept)
        return None

    def scanned(self, node: ast.expr) -> int | None:
        """The axis from the last, -1 or less, along which a running total in `node` goes, None without one."""
        for each in ast.walk(node):
            match each:
                case ast.Call(func=ast.Attribute(value=source, attr=name)) if name in SCANS and self.reads(source):
                    given = [*each.args, *(named.value for named in each.keywords)]
                    rank, axis = len(self.extents(source)), integer(given[0]) if given else None
                    if rank != 1 and (axis is None or axis not in range(-rank, rank)):
                        raise CaptureError(
                            None, f"`{ast.unparse(each)}` runs along one axis of an array: name it, as `axis=-1`"
                        )
                    return -1 if axis is None else axis % rank - rank
        return None

    def shifts(self, node: ast.AST) -> bool:
        """Whether a place in `node` may be another one of its array, as in a window or a reversed axis."""
        return any(isinstance(each, ast.Slice) and ast.unparse(each) != ":" for each in ast.walk(node))

    def sources(self, node: ast.AST, *, places: bool = True) -> Iterator[str]:
        """The arrays whose elements `node` reads, and not only their shape or type.

        Without `places` it leaves out those that only hold the places of a subscript."""
        match node:
            case ast.Attribute(attr="dtype" | "shape" | "size") | ast.Call(func=ast.Name(id="len")):
                return
            case ast.Name(id=name) if name in self.arrays:
                yield name
        inside = [node.value] if isinstance(node, ast.Subscript) and not places else ast.iter_child_nodes(node)
        for child in inside:
            yield from self.sources(child, places=places)

    def takes(self, node: ast.expr) -> bool:
        """Whether `node` makes a whole array: an operator, a function of each element, a reduction or a view."""
        match node:
            case _ if not self.is_whole(node):
                return False
            case ast.Attribute(value=source) | ast.Subscript(value=source):
                makes = self.reads(source)
            case ast.Call(func=function):
                converts = isinstance(function, ast.Attribute) and function.attr in {"neg", "to"} | SCANS
                makes = converts or takes_numbers(node) or self.reduced(node) is not None
            case _:
                makes = isinstance(node, ast.BinOp | ast.Compare | ast.UnaryOp)
        return makes and bool(self.extents(node))

    def view(self, node: ast.Subscript) -> View:
        """What a subscript takes of its source, as NumPy reads it.

        The arrays and the numbers among its places pick together: one axis stands for them where the first of them
        is, or before all others where a slice parts them."""
        extents = self.extents(node.value)
        given, taken = iter(extents), axes_of(node.slice, len(extents))
        picks = tuple((each, None if is_new(each) else next(given, ast.Constant(1))) for each in taken)
        together = [at for at, each in enumerate(taken) if not isinstance(each, ast.Slice) and not is_new(each)]
        gathered = _stretched(*(self.extents(each) for each in taken if self.gathers(each)))
        apart = bool(together) and together[-1] - together[0] >= len(together)
        return View(picks=picks, gathered=gathered, at=0 if apart or not together else together[0])

    def views(self, node: ast.expr) -> bool:
        """Whether `node` is an array or a view of one, so that a row of it is a row of the array."""
        match node:
            case ast.Name(id=name):
                return name in self.arrays
            case ast.Attribute(value=source, attr="T"):
                return len(self.extents(source)) > 1 and self.views(source)
            case ast.Subscript(value=source):
                return self.views(source)
        return False
