import ast
import math
from collections.abc import Sequence

from ...errors import ConstantOverflowError, Span
from ...facts.targets import Feature
from ...frontend import reductions
from ...frontend.memory import Space
from ...types.numbers.floating import acc, widens_to
from ..binding import walked
from ..blocks import is_library
from ..checks import has_invalid_lane
from ..comprehension import renamed
from ..dtypes import BF16, F16, F32, F64, I32, PY_FLOAT, PY_INT, Dtype, Kind, fp, from_sketch, to_sketch
from ..exits import Join
from ..ir import (
    Accumulate,
    Arange,
    Cast,
    Const,
    Expr,
    Fill,
    Intrinsic,
    Load,
    Op,
    Pad,
    Part,
    Reduce,
    Reduction,
    Reshape,
    ScaledTile,
    Scan,
    ScanOp,
    Serves,
    SliceExpr,
    SliceType,
    TileAssign,
    TileLoad,
    TileType,
    Transpose,
    Var,
)
from ..narrow import INSTRUCTED, PRODUCT_REFUSED, SCALES, refuse_product
from ..slices import AxisPart
from ..syntax import assign_to, call_to, located, name_read, name_set
from ..validity import opens_at_zero
from .names import dotted
from .operators import BINOPS, zero_const
from .sequences import Sequences
from .values import AUTO_VALUE, Binding, Packed, Seq, TypeVal

FP8 = (fp(4, 3), fp(5, 2))


def _is_single_return(fn: ast.FunctionDef) -> bool:
    """Whether a helper's body is one `return` of an expression, after its docstring."""
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    return len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None


class Tiles(Sequences):
    """The tiles of a block: how they are made, sliced, folded and multiplied."""

    def visit_BinOp(self, node: ast.BinOp) -> Binding:
        if isinstance(node.op, ast.MatMult):
            return self.product(node)
        lhs = self.binding(node.left)
        saved = self.expected
        if isinstance(lhs, Expr):
            self.expected = self.wider_expected(lhs.dtype)
        try:
            rhs = self.binding(node.right)
        finally:
            self.expected = saved
        lhs = self.widened_left(node, lhs, rhs)
        if isinstance(lhs, Seq) or isinstance(rhs, Seq):
            if isinstance(node.op, ast.Add) and isinstance(lhs, Seq) and isinstance(rhs, Seq):
                if lhs.name != rhs.name:
                    raise self.error(node, f"cannot concatenate {lhs.name} and {rhs.name} register sequences")
                return Seq(lhs.items + rhs.items, lhs.name)
            sequence, count = (lhs, rhs) if isinstance(lhs, Seq) else (rhs, lhs)
            if isinstance(node.op, ast.Mult) and isinstance(sequence, Seq):
                if isinstance(count, Const) and isinstance(count.value, int):
                    return Seq(sequence.items * count.value, sequence.name)
                raise self.sequence_length(node, sequence.name)
            raise self.error(node, f"operator `{ast.unparse(node.op)}` is not defined for a register sequence")
        return self.operate(type(node.op), self.require_expr(lhs, node.left), self.require_expr(rhs, node.right), node)

    def tile_share(self, columns: ast.expr) -> int:
        """The registers each of 32 lanes holds of a tile of 16 rows by `columns` columns."""
        count = int(self.const_value(columns, "argument `n`"))
        if count < 16 or count % 16:
            raise self.error(columns, "a tile in registers has a multiple of 16 columns")
        return count // 2

    def register_results(self, call: Intrinsic, count: int, node: ast.Call) -> Seq:
        """Bind every output of a single instruction before any register is used."""
        held = [self.fresh("_element") for _ in range(count)]
        span = self.module.span(node)
        for index, local in enumerate(held):
            self.assign_name(local, Part(call.type, call, index, count, span=span), node, span)
        return Seq(tuple(self.env[local] for local in held), "tuple")

    def matrix_operands(self, name: str, values: tuple[Expr, ...], node: ast.Call) -> None:
        """Check address spaces and immediate operands before lowering vector copies and matrix loads."""
        if name == "nv.cp_async":
            dst, src, size, valid = values
            if not isinstance(dst, Load) or dst.tensor.space is not Space.SHARED:
                raise self.error(node, "cp_async destination must be a shared tensor element")
            if not isinstance(src, Load) or src.tensor.space is not Space.GLOBAL:
                raise self.error(node, "cp_async source must be a global tensor element")
            if src.dtype != dst.dtype or src.dtype not in (F16, BF16, F32):
                raise self.error(node, "cp_async needs matching f16, bf16 or f32 elements")
            if not isinstance(size, Const) or type(size.value) is not int or size.value not in (4, 8, 16):
                raise self.error(node, "cp_async copies 4, 8 or 16 bytes")
            if not isinstance(valid, Const) or type(valid.value) is not int or not 0 <= valid.value <= int(size.value):
                raise self.error(node, "src_bytes must be a constant between zero and nbytes")
            self.written.add(dst.tensor.path)
        if name in ("nv.ldmatrix_x2", "nv.ldmatrix_x4"):
            src = values[0]
            if not isinstance(src, Load) or src.tensor.space is not Space.SHARED or src.dtype not in (F16, BF16):
                raise self.error(node, "ldmatrix needs a shared f16 or bf16 tensor element")
        if name == "nv.cp_async_wait_group":
            pending = values[0]
            if not isinstance(pending, Const) or type(pending.value) is not int or pending.value not in range(8):
                raise self.error(node, "cp_async_wait_group needs a constant count between 0 and 7")

    def bind_tile(
        self, fn: ast.FunctionDef, param: ast.arg, arg: Expr, span: Span, pure: bool
    ) -> tuple[str, Expr] | None:
        """Bind a tile argument as an expression where it is read once, else as a tile or per-element local."""
        reads = sum(isinstance(n, ast.Name) and n.id == param.arg and isinstance(n.ctx, ast.Load) for n in walked(fn))
        if not pure or self.assigned[param.arg] or not reads:
            self.assign_name(param.arg, arg, param, span)
        elif reads == 1:
            self.env[param.arg] = arg
        elif _is_single_return(fn):
            name = self.fresh(param.arg)
            self.env[param.arg] = var = Var(arg.type, name, span=span)
            self.note_opening(var, arg)
            return name, arg
        else:
            self.assign_name(param.arg, arg, param, span)
            if isinstance(var := self.env[param.arg], Var):
                self.note_whole(var, arg)
                if not self.assigned[param.arg]:
                    self.note_opening(var, arg)
        return None

    def note_whole(self, var: Var, value: Expr) -> None:
        """Record the tile variable `var` just bound to `value` as whole, when `value` is."""
        if not has_invalid_lane(value, self.whole_tiles):
            self.whole_tiles |= {var.name}

    def note_opening(self, var: Var, value: Expr) -> None:
        """Record the axes of the tile `var` along which each valid row holds its first element."""
        if isinstance(var.type, TileType):
            self.opening[var.name] = frozenset(
                axis for axis in range(len(var.type.shape)) if opens_at_zero(value, axis, self.opening)
            )

    def generic(self, arg: Expr, want: Dtype) -> bool:
        """`int`, `Idx` and `float` parameters take a number of any width: the callee is typed by the caller."""
        have = arg.dtype
        scalar = not isinstance(arg.type, TileType)
        return scalar and (
            (want == PY_INT and (have.is_int or have == PY_INT))
            or (want == PY_FLOAT and (have.is_float or have == PY_FLOAT))
        )

    def call_arange(self, node: ast.Call) -> Expr:
        """`arange(n, axis, rank=2, start=s)`: an int32 tile of extent n along `axis`, s + the index."""
        args = self.arguments(node, ("extent",), ("axis", "rank", "start"))
        extent = int(self.const_value(args["extent"], "a tile extent"))
        axis = int(self.const_value(args["axis"], "an axis")) if "axis" in args else 0
        rank = int(self.const_value(args["rank"], "a rank")) if "rank" in args else 1
        if not 0 <= axis < rank:
            raise self.error(node, f"`arange` axis {axis} is out of range for rank {rank}")
        shape = tuple(extent if a == axis else 1 for a in range(rank))
        span = self.module.span(node)
        start = self.convert(I32, self.expr(args["start"]), node) if "start" in args else Const(I32, 0, span=span)
        self.tiled = True
        return Arange(TileType(I32, shape), axis, start, span=span)

    def method_scaled(self, base: Expr, node: ast.Call) -> Expr:
        """`codes.scaled(scales)`: a tile of narrow float codes with a scale for each run of its columns.

        It is the operand of a product that the matrix unit multiplies in block-scaled form."""
        scales = self.expr(self.arguments(node, ("scales",))["scales"])
        span = self.module.span(node)
        if not (isinstance(base.type, TileType) and len(base.type.shape) == 2 and base.dtype in INSTRUCTED):
            raise self.error(node, f"`scaled` takes a rank-2 tile of fp8, fp6 or fp4 codes, got {base.type}")
        if not (isinstance(scales.type, TileType) and len(scales.type.shape) == 2 and scales.dtype in SCALES):
            raise self.error(
                node, f"the scales are a rank-2 tile of e8m0 or f8e4m3fn, one per run of columns, got {scales.type}"
            )
        (rows, cols), (scale_rows, runs) = base.type.shape, scales.type.shape
        if scale_rows != rows or runs == 0 or cols % runs:
            raise self.error(
                node, f"the scales {scales.type.shape} are one row of whole runs for each of the {rows}x{cols} codes"
            )
        self.tiled = True
        return ScaledTile(TileType(base.dtype, base.type.shape), base, scales, span=span)

    def running(self, op: ScanOp, operand: Expr, axis: tuple[int, bool], node: ast.Call) -> Scan:
        """The running combination of a tile along an axis, exclusive or not, as `scan_arguments` gives them."""
        span = self.module.span(node)
        return Scan(operand.type, operand=operand, axis=axis[0], op=op, exclusive=axis[1], span=span)

    def scan_arguments(self, base: Expr, node: ast.Call, name: str) -> tuple[int, bool]:
        """The axis and `exclusive` of `x.<name>(axis=-1, exclusive=False)`, a collective of a block.

        The bound of an `items` loop over rows is no guard of it, since the whole block of a row passes it together."""
        args = self.arguments(node, (), ("axis", "exclusive"))
        axis = self.tile_axis(base, node, name, int(self.const_value(args["axis"], "axis")) if "axis" in args else -1)
        exclusive = bool(self.const_value(args["exclusive"], "exclusive")) if "exclusive" in args else False
        guards = tuple(guard for guard in self.guards if guard not in self.item_bounds)
        if guards and not is_library(self.module):
            self.joins.append(Join(site=self.module.span(node), name=f"{name}()", group="block", guards=guards))
        return axis, exclusive

    def tile_axis(self, base: Expr, node: ast.Call, name: str, axis: int) -> int:
        """`axis` of the tile `base` from its first; a tile of three axes, or an axis it has not, is refused."""
        rank = len(base.type.shape) if isinstance(base.type, TileType) else 0
        if rank not in (1, 2):
            raise self.error(node, f"`{name}()` takes a tile of one or two axes, got {base.type}")
        if not -rank <= axis < rank:
            raise self.error(node, f"axis {axis} is out of range for a tile of {rank} axes")
        return axis % rank

    def method_cumsum(self, base: Expr, node: ast.Call) -> Expr:
        """`x.cumsum(axis=-1, exclusive=False)`: the running sum along one axis of a tile."""
        axis = self.scan_arguments(base, node, "cumsum")
        _, result = reductions.accumulation(base.dtype, None, None, "sum", self.module.span(node))
        return self.running(ScanOp.ADD, self.convert(result, base, node), axis, node)

    def space_arg(self, node: ast.expr) -> Space:
        """A storage space, which the source spells as a name such as "shared" or a member of `Space`."""
        found = node.value if isinstance(node, ast.Constant) else self.module.sketch(node)
        if isinstance(found, str):
            try:
                return Space.of(found)
            except ValueError as error:
                raise self.error(node, str(error)) from None
        raise self.error(node, f'space is a name known at capture, such as "shared", not `{ast.unparse(node)}`')

    def call_zeros(self, node: ast.Call) -> Expr:
        """`zeros(dtype, *extent, space=...)`: a tile of zeros, or with no dtype one its first sum types."""
        if isinstance(first := self.binding(node.args[0]), TypeVal):
            return self.fill(node, first.dtype, zero_const(first.dtype, self.module.span(node)), node.args[1:])
        return self.fill(node, PY_FLOAT, Const(PY_FLOAT, 0.0, span=self.module.span(node)), node.args)

    def call_full(self, node: ast.Call) -> Expr:
        """`full(dtype, value, *extent, space=...)`: a tile of one Python literal, range-checked as dtype."""
        dtype = self.dtype_arg(node.args[0])
        literal = self.expr(node.args[1])
        if not (isinstance(literal, Const) and literal.dtype.is_py):
            raise self.error(
                node.args[1], f"the value of `full` must be a Python number, got `{ast.unparse(node.args[1])}`"
            )
        return self.fill(node, dtype, self.literal_as(literal, dtype, node.args[1]), node.args[2:])

    def fill(self, node: ast.Call, dtype: Dtype, value: Const, extent: Sequence[ast.expr]) -> Expr:
        """A tile of `value` in registers, or in shared memory that the block fills before a barrier."""
        space = next((self.space_arg(k.value) for k in node.keywords if k.arg == "space"), Space.REGISTERS)
        shape = tuple(self.extent(a, "a tile extent") for a in extent)
        if space not in (Space.REGISTERS, Space.SHARED):
            raise self.error(node, f'a tile lives in registers or in shared memory, not in "{space.value}"')
        if space is Space.SHARED and self.is_guarded():
            raise self.error(
                node, "the whole block fills a shared tile before a barrier: declare it outside every `if` and loop"
            )
        if space is Space.SHARED and dtype.bits < 8:
            raise self.error(node, f"a shared tile of {dtype} has no store of its own: use a type of a byte or more")
        if space is Space.SHARED and (needed := math.prod(shape) * dtype.storage_bytes) > self.target.shared_bytes:
            raise self.lacking(
                f"shared {ast.unparse(node.func)}",
                f"the tile needs {needed} bytes of shared memory, and the target has {self.target.shared_bytes}",
                'use a smaller tile or space="registers"',
                node,
            )
        self.tiled = True
        return Fill(TileType(dtype, shape), value=value, space=space, span=self.module.span(node))

    def call_acc(self, node: ast.Call) -> TypeVal:
        """`T.acc(dtype)`: the type a sum of products of `dtype` is kept in, by the rule of the package."""
        return TypeVal(self.accumulator(self.dtype_arg(node.args[0]), node))

    def accumulator(self, dtype: Dtype, node: ast.AST) -> Dtype:
        """The type a sum of `dtype` values is kept in, by the rule of the package: `acc(f16)` is f32."""
        try:
            return from_sketch(acc(to_sketch(dtype)))
        except TypeError as error:
            raise self.error(node, str(error)) from None

    def call_sum(self, node: ast.Call) -> Expr:
        return self.fold(node, "sum")

    def call_any(self, node: ast.Call) -> Expr:
        return self.fold(node, "any")

    def call_all(self, node: ast.Call) -> Expr:
        return self.fold(node, "all")

    def synthetic(self, statements: Sequence[ast.stmt], node: ast.AST) -> None:
        for statement in statements:
            self.stmt(located(statement, node))

    def generator_loops(self, generator: ast.GeneratorExp, body: list[ast.stmt]) -> list[ast.stmt]:
        """The loops and tests of a generator around `body`, whose places are filled from them later."""
        for clause in reversed(generator.generators):
            if clause.is_async:
                raise self.error(generator, "async generators are not supported")
            for condition in reversed(clause.ifs):
                body = [ast.copy_location(ast.If(condition, body, []), condition)]
            body = [ast.copy_location(ast.For(clause.target, clause.iter, body, []), clause.iter)]
        return body

    def fold(self, node: ast.Call, name: str) -> Expr:
        """Fold terms in their own type, or sum in `acc`, widening each term once after it is evaluated."""
        if name != "sum" and any(k.arg == "Acc" for k in node.keywords):
            raise self.error(node, "only sum takes Acc=")
        extreme = name in ("min", "max")
        args = self.arguments(node, ("terms",), ("default",) if extreme else ("Acc",))
        accumulator, default = self.dtype_arg(args["Acc"]) if "Acc" in args else None, args.get("default")
        generator = self.fold_terms(args["terms"], name, accumulator, node)
        bound = [each for clause in generator.generators for each in ast.walk(clause.target)]
        taken = sorted({each.id for each in bound if isinstance(each, ast.Name)} & {*self.env})
        generator = renamed(generator, {each: self.fresh(f"_{each}") for each in taken})
        outer, *inner = generator.generators
        outer, lead, empty = self.fold_over(outer, leads=extreme and not inner and not outer.ifs and default is None)
        if empty and extreme and default is None:
            raise self.error(node, f"`{name}()` of an empty sequence: nothing to fold")
        generator = ast.GeneratorExp(generator.elt, [outer, *inner])
        result = self.fresh(f"_{name}")
        self.assigned[result] = 2
        prefix: list[ast.stmt]
        body: list[ast.stmt]
        suffix: list[ast.stmt] = []
        if name == "sum":
            prefix, body = self.fold_sum(result, generator.elt, accumulator, node)
        elif not extreme:
            prefix, body = self.fold_test(result, name, generator)
        elif lead is not None:
            prefix = [ast.Assign([outer.target], lead), assign_to(result, generator.elt)]
            body = [assign_to(result, call_to(name, name_read(result), generator.elt))]
        else:
            prefix, body, suffix = self.fold_extreme(result, name, generator.elt, default)
        self.synthetic([*prefix, *self.generator_loops(generator, body), *suffix], node)
        return self.require_expr(self.env[result], node)

    def fold_terms(self, source: ast.expr, name: str, accumulator: Dtype | None, node: ast.Call) -> ast.GeneratorExp:
        """The terms of a fold as a generator: the one written, or the items of a sequence or a `range`."""
        if isinstance(source, ast.GeneratorExp):
            return source
        if accumulator is not None and isinstance(source, ast.List | ast.Tuple):
            items: list[ast.expr] = [
                item if isinstance(item, ast.Starred) else self.fold_cast(item, accumulator) for item in source.elts
            ]
            source = located(ast.List(items, ast.Load()), source)
        if self.sequence_candidate(source) or (isinstance(source, ast.Call) and dotted(source.func) == "range"):
            item = self.fresh("_fold_item")
            return ast.GeneratorExp(name_read(item), [ast.comprehension(name_set(item), source, [], 0)])
        message = (
            "min/max lower only the two-operand form"
            if name in ("min", "max")
            else f"in a kernel `{name}` takes one generator expression, a range or a register sequence"
        )
        raise self.error(node, message)

    def fold_over(self, outer: ast.comprehension, *, leads: bool) -> tuple[ast.comprehension, ast.Name | None, bool]:
        """The outer loop of a fold, its iterable evaluated, its first item apart, and whether it is empty.

        leads: whether the fold may start from the first item of a sequence, which the loop then leaves out."""
        lead, loop = None, outer.iter
        if self.sequence_candidate(loop):
            sequence = self.compile_sequence(loop)
            empty = not sequence.items
            if leads and sequence.items:
                lead = name_read(self.fresh("_fold_lead"))
                self.env[lead.id], sequence = sequence.items[0], Seq(sequence.items[1:], sequence.name)
            held = self.fresh("_fold_sequence")
            self.env[held] = sequence
            iterable: ast.expr = name_read(held)
        elif isinstance(loop, ast.Call) and dotted(loop.func) == "range" and all(map(self.known_constant, loop.args)):
            low, high, step = self.range_bounds(loop)
            constant = isinstance(low, Const) and isinstance(high, Const)
            empty = constant and not range(int(low.value), int(high.value), step)
            bounds = self.hold(low, loop, "_fold_lo"), self.hold(high, loop, "_fold_hi")
            iterable = located(call_to("range", *bounds, ast.Constant(step)), loop)
        else:
            return outer, None, False
        return ast.comprehension(outer.target, iterable, outer.ifs, outer.is_async), lead, empty

    def fold_sum(
        self, result: str, term: ast.expr, accumulator: Dtype | None, node: ast.Call
    ) -> tuple[list[ast.stmt], list[ast.stmt]]:
        """A sum of `term` from 0, or from 0.0 where a term is written as a float."""
        if accumulator is not None:
            zero = self.fresh("_fold_zero")
            self.env[zero] = Const(accumulator, 0, span=self.module.span(node))
            initial, term = name_read(zero), self.fold_cast(term, accumulator)
        else:
            arms = [term.body, term.orelse] if isinstance(term, ast.IfExp) else [term]
            floats = any(isinstance(each, ast.Constant) and isinstance(each.value, float) for each in arms)
            initial = ast.Constant(0.0 if floats else 0)
        return [assign_to(result, initial)], [ast.AugAssign(name_set(result), ast.Add(), term)]

    @staticmethod
    def fold_test(result: str, name: str, generator: ast.GeneratorExp) -> tuple[list[ast.stmt], list[ast.stmt]]:
        """`any` or `all` of the terms; a single loop over numbers ends at the first one that decides."""
        found: list[ast.stmt] = [assign_to(result, ast.Constant(name == "any"))]
        match generator.generators:
            case [ast.comprehension(iter=ast.Call(func=func))] if dotted(func) in ("range", "reversed", "zip"):
                found.append(ast.Break())
        test = ast.If(generator.elt, *((found, []) if name == "any" else ([], found)))
        return [assign_to(result, ast.Constant(name == "all"))], [test]

    def fold_extreme(
        self, result: str, name: str, term: ast.expr, default: ast.expr | None
    ) -> tuple[list[ast.stmt], list[ast.stmt], list[ast.stmt]]:
        """The least or the greatest of the terms, started by the first; none give `default` or an error."""
        first, held = self.fresh("_first"), self.fresh("_term")
        self.assigned[first] = self.assigned[held] = 2
        prefix: list[ast.stmt] = [assign_to(first, ast.Constant(True)), assign_to(result, ast.Constant(0))]
        starts: list[ast.stmt] = [assign_to(result, name_read(held)), assign_to(first, ast.Constant(False))]
        joins: list[ast.stmt] = [assign_to(result, call_to(name, name_read(result), name_read(held)))]
        error = call_to("ValueError", ast.Constant(f"{name}() iterable argument is empty"))
        none = ast.Raise(error, None) if default is None else assign_to(result, default)
        body: list[ast.stmt] = [assign_to(held, term), ast.If(name_read(first), starts, joins)]
        return prefix, body, [ast.If(name_read(first), [none], [])]

    def fold_cast(self, node: ast.expr, dtype: Dtype) -> ast.Call:
        """Delay widening until the synthetic fold visits a term, before any snapshot or multiplication."""
        name = self.fresh("_fold_widen")
        self.fold_types[name] = dtype
        return located(call_to(name, node), node)

    def fold_term(self, node: ast.expr, dtype: Dtype) -> Expr:
        """Evaluate a term in its own type, then widen once, so a product keeps its own rounding."""
        term = self.expr(node)
        source = term.dtype
        if source.is_py:
            return self.coerce(term, dtype, node)
        if not widens_to(to_sketch(source), to_sketch(dtype)):
            raise self.error(
                node,
                f"term `{ast.unparse(node)}` has dtype {source}, which does not convert losslessly to "
                f"accumulator {dtype}; convert explicitly",
            )
        return self.convert(dtype, term, node)

    def call_slice(self, node: ast.Call) -> Expr:
        return AxisPart(self, None, 0, node).lanes()

    def method_mma(self, base: Expr, node: ast.Call) -> Var:
        """`a.mma(b, acc)`: `acc + a @ b` in a fresh float32 tile, the same Accumulate as `+=`."""
        args = self.arguments(node, ("other", "acc"), ("promote_every",))
        if "promote_every" in args:
            raise self.error(
                args["promote_every"],
                "`promote_every` is not lowered yet: the Hopper FP8 partial promotion needs the opaque-instruction "
                "contract (#num-opaque); call `mma` without it",
            )
        return self.fresh_product(base, self.expr(args["other"]), node, "mma", start=self.expr(args["acc"]))

    def method_tile(self, base: Expr, node: ast.Call) -> SliceExpr:
        """`id.tile(n)` is the slice [id * n, id * n + n)."""
        return self.tile_slice(base, int(self.const_value(node.args[0], "a tile size")), node)

    def tile_slice(self, index: Expr, size: int, node: ast.AST) -> SliceExpr:
        if size <= 0:
            raise self.error(node, f"a tile size must be positive, got {size}")
        span = self.module.span(node)
        start = self.binary(Op.MUL, Cast(PY_INT, index, span=span), Const(PY_INT, size, span=span), node)
        return SliceExpr(SliceType(size), start, span=span)

    def block_tile(self, node: ast.Call) -> SliceExpr | Packed:
        """`block.tile(bn)`, the tile along x, or `block.tile(bm, bn)`, rows along y and columns along x."""
        sizes = [int(self.const_value(a, "a tile size")) for a in node.args]
        if node.keywords or not 1 <= len(sizes) <= 2:
            raise self.error(node, "`block.tile` takes one size (along x) or two (rows along y, columns along x)")
        axes = "yx"[-len(sizes) :]
        tiles = tuple(
            self.tile_slice(self.intrinsic(f"block.index.{axis}", [], node), size, node)
            for axis, size in zip(axes, sizes, strict=True)
        )
        return tiles[0] if len(tiles) == 1 else Packed(tiles)

    def reduce(
        self,
        op: Reduction,
        base: Expr,
        axis: int,
        keepdims: bool,
        node: ast.Call | ast.BinOp | ast.stmt,
        dtype: Dtype | None = None,
        *,
        serves: Serves | None = None,
    ) -> Expr:
        """The reduction, checked: an integer fold must stay in its type, and a maximum needs a valid lane."""
        shape = base.shape
        out = shape[:axis] + ((1,) if keepdims else ()) + shape[axis + 1 :]
        acc = I32 if op is Reduction.COUNT else base.dtype
        result = I32 if op is Reduction.COUNT else (acc if dtype is None else dtype)
        reduced = Reduce(
            TileType(result, out) if out else result,
            op,
            base,
            axis,
            keepdims,
            acc=acc,
            serves=serves,
            span=Span.of_method(self.module.file, node) if isinstance(node, ast.Call) else self.module.span(node),
        )
        return self.checked(reduced)

    def pad_step(self, base: Expr, func: ast.Subscript, node: ast.Call) -> Expr:
        """`x.pad[before, after](fill)` grows every axis by lanes of `fill`, `before` ahead and `after` behind."""
        if not isinstance(base.type, TileType):
            raise self.error(node, f"`pad` grows a tile, got {base.type}")
        if not isinstance(func.slice, ast.Tuple) or len(func.slice.elts) != 2:
            raise self.error(node, "`pad` takes two amounts, before and after, applied to every axis")
        before, after = (self.const_value(each, "a `pad` size") for each in func.slice.elts)
        fill = self.const_value(self.arguments(node, ("fill",))["fill"], "the pad value")
        if type(before) is not int or type(after) is not int or min(before, after) < 0:
            raise self.error(node, "`pad` takes integers of at least 0")
        if not base.dtype.fits(fill) or (base.dtype.is_int and type(fill) is not int):
            raise self.error(
                node, f"`pad` fills a {base.dtype} tile with {fill!r}, which does not fit it", ConstantOverflowError
            )
        return Pad(
            type=TileType(base.dtype, tuple(extent + before + after for extent in base.shape)),
            operand=base,
            before=before,
            after=after,
            fill=fill if base.dtype.is_int else float(fill),
            span=self.module.span(node),
        )

    def updated(self, node: ast.AugAssign) -> Expr:
        """The value `node` updates, read without that read counting as a use of a literal local's type."""
        self.augmenting = node.target.id if isinstance(node.target, ast.Name) else None
        try:
            return self.expr(node.target)
        finally:
            self.augmenting = None

    def accumulate_product(self, node: ast.AugAssign, product: ast.BinOp) -> None:
        """`acc += a @ b`, where a `zeros(r, c)` accumulator first takes the product's accumulator type."""
        acc, lhs, rhs = self.updated(node), self.expr(product.left), self.expr(product.right)
        if isinstance(node.target, ast.Name) and isinstance(acc, Var):
            acc = self.retype(node.target.id, acc, self.accumulator(lhs.dtype, node), node) or acc
        self.accumulate(node, acc, lhs, rhs, product)

    def update_operands(self, node: ast.AugAssign) -> tuple[Expr, Expr]:
        """The value an augmented assignment updates, and the value it updates it by."""
        current = self.updated(node)
        held = current.dtype
        if isinstance(node.op, ast.Add | ast.Sub) and (held.is_float or held.is_py):
            self.widening = held if held.is_float else AUTO_VALUE
        try:
            operand = self.expr(node.value)
            operand = self.accumulated(operand, node) if self.widening is not None else operand
        finally:
            self.widening = None
        operand = self.numbered(BINOPS[type(node.op)], operand, current, node)
        if isinstance(node.target, ast.Name) and isinstance(current, Var) and node.target.id in self.weak:
            current = self.retype(node.target.id, current, operand.dtype, node) or current
        return current, operand

    def product(self, node: ast.BinOp) -> Expr:
        """`a @ b` outside `acc += a @ b`: the product in a fresh float32 tile, as in `s = q @ kt`."""
        lhs, rhs = (self.whole(self.binding(side), side) for side in (node.left, node.right))
        ranks = [len(o.type.shape) if isinstance(o.type, TileType) else 0 for o in (lhs, rhs)]
        if sorted(ranks) in ([1, 1], [1, 2]):
            return self.row_product(lhs, rhs, node)
        return self.fresh_product(lhs, rhs, node, "@")

    def row_product(self, lhs: Expr, rhs: Expr, node: ast.BinOp) -> Expr:
        """`a @ b` where an operand is one row: the products summed along the shared axis, as in NumPy."""
        if lhs.shape[-1] != rhs.shape[0]:
            raise self.error(node, f"`@` sums over one shared axis, got tiles of shape {lhs.shape} and {rhs.shape}")
        matrix, vector, axis = (rhs, lhs, 0) if len(rhs.shape) == 2 else (lhs, rhs, len(lhs.shape) - 1)
        if isinstance(matrix, Transpose):
            matrix, axis = matrix.operand, 1 - axis
        if axis < len(matrix.shape) - 1:
            column = TileType(vector.dtype, (*vector.shape, 1))
            vector = Reshape(type=column, operand=vector, span=self.module.span(node))
        products = self.binary(Op.MUL, self.summand(matrix, node), self.summand(vector, node), node)
        return self.reduce(Reduction.SUM, products, axis, keepdims=False, node=node)

    def summand(self, value: Expr, node: ast.BinOp) -> Expr:
        """`value` in the type a sum of its elements accumulates in."""
        acc, _ = reductions.accumulation(value.dtype, None, None, "sum", self.module.span(node))
        return self.convert(acc, value, node)

    def fresh_product(self, lhs: Expr, rhs: Expr, node: ast.AST, spelling: str, start: Expr | None = None) -> Var:
        """The product of two rank-2 tiles in a new float32 tile, from `start`; `spelling` is the operator."""
        if not all(isinstance(o.type, TileType) and len(o.type.shape) == 2 for o in (lhs, rhs)):
            raise self.error(node, f"`{spelling}` needs two rank-2 tiles, got {lhs.type} and {rhs.type}")
        span = self.module.span(node)
        shape = (lhs.shape[0], rhs.shape[1])
        if start is not None and start.type != TileType(F32, shape):
            got = f"{start.type.dtype} {start.type.shape}" if isinstance(start.type, TileType) else f"{start.type}"
            raise self.error(node, f"`{spelling}` sums in f32: the accumulator is {got}, the product is f32 {shape}")
        acc = Var(TileType(F32, shape), self.fresh("product"), span=span)
        self.tiles[acc.name], self.tiled = acc, True
        init = Fill(TileType(F32, shape), value=zero_const(F32, span), span=span) if start is None else start
        self.out.append(TileAssign(acc, init, span=span))
        self.accumulate(node, acc, lhs, rhs, node)
        return acc

    def accumulate(self, node: ast.AST, acc: Expr, lhs: Expr, rhs: Expr, product: ast.AST) -> None:
        """Add a product to a tile, its operands widened losslessly unless the matrix unit takes them."""
        if not (isinstance(acc, Var) and isinstance(acc.type, TileType)):
            raise self.error(node, "the target of `+= a @ b` must be a tile variable")
        if not (
            isinstance(lhs.type, TileType)
            and isinstance(rhs.type, TileType)
            and len(lhs.type.shape) == len(rhs.type.shape) == 2
        ):
            raise self.error(product, f"`@` needs two rank-2 tiles, got {lhs.type} and {rhs.type}")
        (m, k), (k2, n) = lhs.type.shape, rhs.type.shape
        operands = (lhs.type.dtype, rhs.type.dtype)
        fp8 = all(d in FP8 for d in operands)
        scaled = isinstance(lhs, ScaledTile) and isinstance(rhs, Transpose) and isinstance(rhs.operand, ScaledTile)
        carries = isinstance(lhs, ScaledTile) or isinstance(rhs, ScaledTile)
        carries = carries or (isinstance(rhs, Transpose) and isinstance(rhs.operand, ScaledTile))
        if carries and not scaled:
            raise self.error(
                product,
                "a block-scaled product is `a.scaled(sa) @ w.scaled(sw).transpose()`: both operands carry scales along "
                "k, and the right one is the (n, k) tile of the weights, transposed",
            )
        if refused := next((d for d in operands if d in PRODUCT_REFUSED), None):
            refuse_product(refused, self.target, self.module.span(product))
        if fp8 and not scaled and not (isinstance(lhs, TileLoad) and isinstance(rhs, TileLoad)):
            raise self.lacking(
                "fp8 matrix product",
                "fp8 matrix operands must be direct TileLoad operands; no fp8 expression decode exists",
                "load fp8 tiles directly or use f16 or bf16 operands",
                product,
            )
        wide = F64 in operands
        if wide and Feature.FLOAT64 not in self.target.features:
            raise self.lacking(
                "`@` on float64 operands",
                "the target has no float64 arithmetic, and a float64 product needs a float64 accumulator",
                "multiply in float32 (`.to(T.f32)` on both operands), or call la.matmul, which takes float64 where "
                "its library has it",
                product,
            )
        if wide and operands != (F64, F64):
            raise self.lacking(
                "`@` mixing float64 with another dtype",
                f"a product takes two operands of one float dtype, and got {operands[0]} and {operands[1]}",
                "convert both operands to float64, or both to float32, with .to(...) before the product",
                product,
            )
        integer = all(d.is_int for d in operands)
        if not integer and any(d.is_int for d in operands):
            raise self.error(product, f"`@` mixes an integer with a float operand, got {operands[0]} and {operands[1]}")
        if not wide and not integer and any(d.kind is not Kind.FLOAT or d.bits > 32 for d in operands):
            raise self.error(product, f"`@` needs float operands of at most 32 bits, got {operands[0]}, {operands[1]}")
        if k != k2:
            raise self.error(product, f"inner dimensions of `@` differ: {lhs.type.shape} @ {rhs.type.shape}")
        product_dtype = F64 if wide else I32 if integer else F32
        if acc.type != TileType(product_dtype, (m, n)):
            raise self.error(
                node,
                f"the accumulator is {acc.type.dtype} {acc.type.shape}, the product is {product_dtype} ({m}, {n}); "
                "integer products accumulate in int32, and float products in float32",
            )
        units = {(str(a), str(b)) for a, b, _ in self.target.tensor_core}
        taken = (str(operands[0]), str(operands[1])) in units
        if not (fp8 or taken or scaled) and operands[0] != operands[1]:
            narrow = all(d.kind is Kind.FLOAT and d.bits <= 8 for d in operands)
            held = F16 if narrow and (str(F16), str(F16)) in units else product_dtype
            lhs, rhs = self.convert(held, lhs, product), self.convert(held, rhs, product)
        self.out.append(Accumulate(acc, lhs, rhs, span=self.module.span(node)))
