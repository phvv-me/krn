import ast
from abc import abstractmethod
from collections.abc import Sequence
from types import FunctionType

from ..._internals import half, operation
from ..._internals.operation import Aligned as AlignedLowering
from ..._internals.operation import Built as BuiltLowering
from ..._internals.operation import Key as OperationKey
from ...errors import CaptureError, MethodNotImplemented, PerformanceWarning, Span
from ...facts import catalog
from ...facts.targets import Feature
from ...frontend.tensor import Tensor
from ...frontend.tile import Tile
from ...runtime.settings import current_settings
from ...types.numbers.floating import cfp
from ...types.rounding import Rounding
from .. import narrow as narrow_floats
from .. import tabled
from ..binding import parameters
from ..checks import Check, Checks
from ..dtypes import (
    BF16,
    C32,
    F16,
    F32,
    F64,
    F128,
    HALF,
    I32,
    PY_COMPLEX,
    PY_FLOAT,
    PY_INT,
    U1,
    Dtype,
    Kind,
    Sketch,
    from_sketch,
    is_sketch_type,
    part_of,
)
from ..fold import fold as fold_expr
from ..fold import operations
from ..ir import (
    LIBM_PREFIX,
    Binary,
    Cast,
    Const,
    Expr,
    Fn,
    Intrinsic,
    Math,
    Op,
    Reduction,
    Route,
    Serves,
    SliceType,
    TensorType,
    TileType,
    ValueType,
)
from ..numerics import float128_refusal
from ..performance import warn_once
from ..signature import group_of
from ..source import PY_NAMES, Module
from ..syntax import located
from .composites import COMPLEX_TAKES, DYADIC_FILE, shaped
from .names import element_name, generic_names
from .operators import ROUNDED_FILE, union_members
from .scope import retype
from .tiles import Tiles
from .values import Absent, Binding, Lowered, Packed, TensorVal, TypeVal, VersionVal

NARROWED = {Rounding.DOWN: "float_down", Rounding.UP: "float_up", Rounding.ZERO: "float_inward"}


SIDES = {"rd": Rounding.DOWN, "ru": Rounding.UP, "rz": Rounding.ZERO}


FLOATS = (F32, F64)


PRINTED_FLOATS = (F16, BF16, F32, F64)


def element_dtype(type: ValueType) -> Dtype:
    return type.dtype if isinstance(type, TileType) else type if isinstance(type, Dtype) else PY_INT


def returns_integer(module: Module, fn: ast.FunctionDef) -> bool:
    """Whether the return annotation of a function names an integer type, as `ilogb(x) -> i32` does."""
    return fn.returns is not None and any(
        is_sketch_type(found := module.sketch(part)) and from_sketch(found).is_int
        for part in ast.walk(fn.returns)
        if isinstance(part, ast.Name)
    )


def adopted_dtype(dtype: Dtype, typed: Dtype | None) -> Dtype:
    """The dtype a Python number takes from the typed operand of its call; a float takes no integer type."""
    if dtype == PY_COMPLEX and typed is not None and typed.is_complex:
        return typed
    if not dtype.is_py or typed is None or (dtype == PY_FLOAT and not (typed.is_float or typed.is_complex)):
        return dtype
    return typed


class _Services(operation.Services):
    """The services of one call, bound to its node, for a builder that asks for an operation.

    The call makes it with the same temporaries, guards and conversions that it makes its own."""

    def __init__(self, owner: Operations, node: ast.Call, key: OperationKey) -> None:
        self.owner = owner
        self.node = node
        self.key = key

    def binary(self, op: Op, lhs: Expr, rhs: Expr) -> Expr:
        return self.owner.binary(op, lhs, rhs, self.node)

    def bound(self, name: str) -> Dtype | None:
        return dict(self.key.binds).get(name)

    def checked(self, result: Expr, explicit: bool = False) -> Expr:
        return self.owner.checked(result, explicit)

    def coerce(self, value: Expr, dtype: Dtype) -> Expr:
        return self.owner.coerce(value, dtype, self.node)

    def convert(self, dtype: Dtype, value: Expr) -> Expr:
        return self.owner.convert(dtype, value, self.node)

    def lane_bits(self, value: Expr, lane: Dtype) -> Expr:
        return self.owner.lane_bits(value, lane, self.node)

    def lane_value(self, bits: Expr, lane: Dtype) -> Expr:
        return self.owner.lane_value(bits, lane, self.node)

    def math(self, fn: Fn, operands: Sequence[Expr]) -> Expr:
        return self.owner.math(fn, operands, self.node)

    def reduce(
        self,
        op: Reduction,
        operand: Expr,
        axis: int,
        keepdims: bool,
        dtype: Dtype | None = None,
        serves: Serves | None = None,
    ) -> Expr:
        return self.owner.reduce(op, operand, axis, keepdims, self.node, dtype, serves=serves)

    def temporary(self, value: Expr) -> Expr:
        return self.owner.temporary(value)


class Operations(Tiles):
    """The calls of the functions of krn, each lowered by the row of the target for its operands."""

    @abstractmethod
    def enter_body(
        self, function: FunctionType, key: OperationKey, version: str, pushed: list[tuple[FunctionType, OperationKey]]
    ) -> None: ...

    def helper_barrier(self, name: str) -> None:
        """Note a block or grid barrier that a helper of the user's makes under a branch of its own.

        The call that starts the helper is refused for it, as for a join at the call."""
        barrier = name.partition(".")[0] in ("block", "grid") and operation.is_collective(name)
        if barrier and self.frames and self.is_guarded():
            self.join(self.frames[0].name, group_of(name), self.call_sites[0])

    def adopted_literals(
        self, module: Module, fn: ast.FunctionDef, args: list[Binding | None], skip: int, node: ast.Call
    ) -> list[Binding | None]:
        """The arguments of a helper, each Python number in the type of a typed number beside it.

        Its parameter must admit the type, and the rule is the one that chooses an operation's row (M-4), so the body
        computes in the type its call was keyed by."""
        numbers = [
            arg.dtype if isinstance(arg, Expr) and not arg.dtype.is_py and arg.dtype not in (U1, PY_COMPLEX) else None
            for arg in args
        ]
        if (first := next(filter(None, numbers), None)) is None:
            return args
        generic, annotations = generic_names(fn), [parameter.annotation for parameter in parameters(fn)[skip:]]
        annotations += [None] * (len(args) - len(annotations))
        names = [
            next((name for member in union_members(each) if (name := element_name(member)) in generic), None)
            if each
            else None
            for each in annotations
        ]
        bound = {name: dtype for name, dtype in zip(names, numbers, strict=False) if name and dtype}
        adopted = list(args)
        for place, (arg, annotation, name) in enumerate(zip(args, annotations, names, strict=False)):
            source = bound.get(name) if name else first
            if source is None or not isinstance(arg, Expr) or not (arg.dtype.is_py or arg.dtype == PY_COMPLEX):
                continue
            if annotation is not None and self.declared_dtype(module, annotation) is not None:
                continue
            target = adopted_dtype(arg.dtype, source)
            fits = not isinstance(arg, Const) or (target.part or target).literal_error(arg.value) is None
            if fits and target != arg.dtype and not self.stays_python(module, None if name else annotation, target):
                adopted[place] = self.coerce(arg, target, node)
        return adopted

    def stays_python(self, module: Module, annotation: ast.expr | None, target: Dtype) -> bool:
        """Whether a Python number passed to a parameter keeps its Python type instead of adopting `target`.

        A union such as `int | float` adopts no type, an `int` parameter no float or complex one, and `T.Integer` none
        that it does not admit."""
        if annotation is None:
            return False
        members = union_members(annotation)
        names = [member.id for member in members if isinstance(member, ast.Name) and member.id in PY_NAMES]
        if not names:
            return not self.admits(module, ast.TypeVar("", bound=annotation), target)
        if len(names) != len(members):
            return False
        return len(names) > 1 or (names[0] == "int" and (target.is_float or target.is_complex))

    def version_named(self, written: ast.expr) -> str | None:
        """The version that a `method=` names: a string, a `T.Method` argument of the kernel, or None."""
        match written.value if isinstance(written, ast.Constant) else self.binding(written):
            case str() as name:
                return name
            case VersionVal(name=name):
                return name
            case None | Absent():
                return None
        reason = '`method` names a version with a string, such as `method="precise"`, or with a `T.Method` argument'
        raise self.error(written, reason)

    def one_version(self, function: FunctionType, node: ast.Call, named: str) -> None:
        """Refuse the device's own version of a call that no row answered, which has krn's alone."""
        if node not in self.answered and named == operation.NATIVE:
            reason = (
                f"`{function.__name__}` has no `{named}` version of this operand: it has `precise`, one table or path"
            )
            raise self.error(node, reason, MethodNotImplemented)
        self.answered.discard(node)

    def selected(self, function: FunctionType, node: ast.Call) -> tuple[FunctionType, ast.Call]:
        """The operation that the mode of a call selects, and the call without its mode."""
        selection = operation.selection_of(function)
        if selection is None:
            return function, node
        _, definition = self.definition_of_function(function)
        names = [parameter.arg for parameter in parameters(definition)]
        written = self.mode_argument(function, selection.parameter, len(names), node)
        mode = selection.default if written is None else self.constant_mode(written)
        if not isinstance(mode, selection.kind):
            given = "no value" if written is None else f"`{ast.unparse(written)}`"
            raise self.error(
                written or node,
                f"`{function.__name__}` reads `{selection.parameter}` when the kernel is captured, so it is a constant "
                f"of krn.types ({selection.kind.__name__}), got {given}",
            )
        try:
            chosen, constants = selection.choose(mode)
        except KeyError:
            raise self.error(
                written or node, f"`{function.__name__}` has no row for `{selection.parameter}` {mode.name}"
            ) from None
        operands = self.operands_in_order(function, names, selection.parameter, node)
        added = [ast.keyword(arg=name, value=ast.Constant(value)) for name, value in constants.items()]
        call = ast.Call(node.func, operands, added)
        return chosen or function, located(call, node)

    def mode_argument(self, function: FunctionType, parameter: str, operands: int, node: ast.Call) -> ast.expr | None:
        """The argument a call gives the mode `parameter`, by position after the operands or by keyword."""
        after = node.args[operands:]
        named = [keyword.value for keyword in node.keywords if keyword.arg == parameter]
        if len(after) + len(named) > 1:
            raise self.error(
                (after + named)[1],
                f"`{function.__name__}` takes {operands} operands and `{parameter}`, and this call gives more",
            )
        return next(iter(after + named), None)

    def constant_mode(self, written: ast.expr) -> Sketch | None:
        """The value of a mode written with constants of `krn.types`, or None for anything else."""
        if any(isinstance(part, ast.Name) and part.id in self.env for part in ast.walk(written)):
            return None
        try:
            return self.module.evaluate(written)
        except CaptureError, ValueError:
            return None

    def operands_in_order(
        self, function: FunctionType, names: Sequence[str], parameter: str, node: ast.Call
    ) -> list[ast.expr]:
        """The operands of a call of a function with a mode, in the order of its parameters."""
        given = dict(zip(names, node.args, strict=False))
        for keyword in node.keywords:
            if keyword.arg == parameter:
                continue
            if keyword.arg is None or keyword.arg not in names or keyword.arg in given:
                name = "**" if keyword.arg is None else keyword.arg
                raise self.error(keyword.value, f"`{function.__name__}` got an unexpected argument `{name}`")
            given[keyword.arg] = keyword.value
        if missing := [name for name in names if name not in given]:
            raise self.error(node, f"`{function.__name__}` needs a value for `{missing[0]}`")
        return [given[name] for name in names]

    def native_row_call(self, node: ast.Call) -> Binding | None:
        """`_native_row(x)`: the printed row of the operation whose body is expanded, on these operands."""
        if not self.operations:
            raise self.error(node, "`_native_row` is called outside the body of an operation")
        function, _ = self.operations[-1]
        args = [self.binding(argument) for argument in node.args]
        key = self.operation_key(function, args)
        native = operation.native_lowering(key)
        if native is None:
            reason = f"has no printed row on {self.target.arch}, so a composed body has no native form to keep"
            raise self.error(node, f"`{function.__qualname__}` {reason}")
        return self.printed(function.__qualname__, native.name, args, node, key.operands)

    def as_fraction(self, node: ast.Call, result: Binding | None) -> Binding | None:
        """The result of a call that computed in a float for a fraction operand, placed back as a fraction."""
        like = self.fractions.pop(node, None)
        if like is None or not isinstance(result, Expr) or not result.dtype.is_float:
            return result
        return self.call_row(DYADIC_FILE, "_dyadic", [result, like], node)

    def back_type(self, narrowed: list[Dtype], result: Binding | None) -> Dtype | None:
        """The type that a call computed in a wider type is rounded back to, or None where it is kept."""
        if not narrowed or not isinstance(result, Expr):
            return None
        held, got = narrowed[0], result.dtype
        if got == self.wider(held):
            return held
        return part_of(held) if held.is_complex and got == F32 else None

    def narrowed_back(self, function: FunctionType, dtype: Dtype, result: Expr, node: ast.Call) -> Expr:
        """The f32 result of an emulated call rounded once to its type."""
        side = SIDES.get(function.__qualname__.rsplit("_", 1)[-1])
        if side is None:
            return self.user_convert(dtype, result, node)
        return self.call_row(ROUNDED_FILE, NARROWED[side], [result, TypeVal(dtype)], node)

    def lower_floats(
        self,
        function: FunctionType,
        args: list[Binding | None],
        node: ast.Call,
        pushed: list[tuple[FunctionType, OperationKey]],
    ) -> Lowered:
        """The call of `function` on its rows, its integer operands converted to the float it takes."""
        floats = self.float_arguments(function, args, node)
        return self.lower_operation(function, floats, node, pushed)

    def narrow_call(
        self,
        function: FunctionType,
        args: list[Binding | None],
        node: ast.Call,
        pushed: list[tuple[FunctionType, OperationKey]],
        narrowed: list[Dtype],
    ) -> Lowered:
        """The lowering of a call, in a wider type where the target has no form of the function for its own.

        A function of one float of 8 bits or fewer reads a table of every code."""
        if not self.target.has(Feature.FLOAT128) and any(isinstance(arg, Expr) and arg.dtype == F128 for arg in args):
            raise float128_refusal(self.target, self.module.span(node))
        args = self.float_arguments(function, args, node)
        held = [arg.dtype for arg in args if isinstance(arg, Expr) and not isinstance(arg.type, SliceType)]
        narrow = next((dtype for dtype in held if dtype in narrow_floats.FORMATS), None)
        if narrow is not None and (read := self.table_read(function.__name__, narrow, args, node)) is not None:
            return read
        narrow = narrow or self.half_without_row(function, args, held, node)
        if narrow is None or function.__name__ in tabled.SELECTING:
            return self.lower_floats(function, args, node, pushed)
        if narrow not in HALF and narrow != C32:
            self.warn_emulated(narrow, node)
        wide = [
            self.user_convert(self.wider(narrow), self.coerce(arg, narrow, node), node)
            if isinstance(arg, Expr) and arg.dtype in (narrow, PY_FLOAT)
            else arg
            for arg in args
        ]
        narrowed.append(narrow)
        return self.lower_floats(function, wide, node, pushed)

    def half_without_row(
        self, function: FunctionType, args: list[Binding | None], held: Sequence[Dtype], node: ast.Call
    ) -> Dtype | None:
        """The half precision type or `c32` of an operand that only a wider type has a row for on the target."""
        found = next((dtype for dtype in held if dtype in HALF or dtype == C32), None)
        if found is None:
            return None
        key = self.operation_key(function, args, node)
        return found if half.wider_of(key, found) == self.wider(found) else None

    def warn_emulated(self, dtype: Dtype, node: ast.AST) -> None:
        """Warn a kernel once for each function that has no form for the narrow `dtype`, so computes wider."""
        if self.entry is None:
            return
        kernel, anchor = self.entry
        name = ast.unparse(node.func) if isinstance(node, ast.Call) else "a function"
        message = (
            f"{name} has no {dtype} form on {self.target.arch}: it computes in {self.wider(dtype)} and rounds once "
            f"to {dtype}"
        )
        span = self.module.span(node)
        warn_once(kernel, self.target.arch, f"emulated:{dtype}:{name}", message, PerformanceWarning, span, anchor)

    def table_read(self, name: str, dtype: Dtype, args: Sequence[Binding | None], node: ast.AST) -> Expr | None:
        """The function `name` of one float of 8 bits or fewer, read from its table of every code, if it has one."""
        match args:
            case [Expr() as operand] if data := tabled.table(dtype, name):
                read = tabled.intrinsic(dtype.bits, data)
                return Intrinsic(operand.type, read, (operand,), span=self.module.span(node))
        return None

    def float_arguments(
        self, function: FunctionType, args: list[Binding | None], node: ast.Call
    ) -> list[Binding | None]:
        """The arguments of a float function, an integer or a fraction as the widest float one of them takes.

        Python numbers alone have no type of their own, and compute in f32."""
        module, definition = self.definition_of_function(function)
        if returns_integer(module, definition):
            return args
        typevars = {p.name: p for p in definition.type_params if isinstance(p, ast.TypeVar)}
        site, family = self.module.span(node), type(self.target)
        found = []
        for index, (param, value) in enumerate(zip(parameters(definition), args, strict=True)):
            if isinstance(value, Expr) and (bound := self.element_binding(module, param, value, set(typevars), site)):
                found.append((index, value, *bound))
        plain = bool(found) and all(dtype in (PY_INT, PY_FLOAT) for *_, dtype in found)
        if plain and not any(self.admits(module, typevars[name], I32) for _, _, name, _ in found):
            numbers = {index: self.convert(F32, value, node) for index, value, *_ in found}
            return [numbers.get(index, given) for index, given in enumerate(args)]
        integers = [
            (index, value, dtype)
            for index, value, name, dtype in found
            if (wide := self.held_float(dtype)) is not None
            and not self.admits(module, typevars[name], dtype)
            and self.admits(module, typevars[name], wide)
            and not operation.has_row_for(function, dtype, family)
            and not operation.refuses_type(function, dtype, family)
        ]
        if not integers:
            return args
        target = max(filter(None, (self.held_float(dtype) for _, _, dtype in integers)), key=lambda wide: wide.bits)
        if any(dtype.is_float and dtype != target for _, _, _, dtype in found):
            return args
        source = integers[0][2]
        if target == F64 and not self.target.has(Feature.FLOAT64) and not source.is_rational:
            raise self.error(
                node,
                f"`{function.__name__}` of the {source} operand computes in {target}, and {self.target.arch} has no "
                f"{target}; convert the operand with `x.to(T.f32)`",
            )
        converted = list(args)
        for index, value, _ in integers:
            converted[index] = self.float_operand(value, target, node)
        sources = ", ".join(sorted({str(dtype) for _, _, dtype in integers}))
        text = f"{function.__qualname__} on {self.target.arch}: converted {sources} to {target}"
        self.routes.append(Route(name=function.__qualname__, kind="converted", text=text, span=site))
        return converted

    def float_operand(self, value: Expr, target: Dtype, node: ast.Call) -> Expr:
        """An integer or a fraction operand converted to the float `target` of its call."""
        if value.dtype.is_rational:
            self.fractions.setdefault(node, value)
            return self.user_convert(target, value, node)
        digits = value.dtype.bits - int(value.dtype.kind is Kind.SINT)
        if digits <= target.man + 1:
            return self.convert(target, value, node)
        span = self.module.span(node)
        operand = self.temporary(value)
        wide = self.temporary(self.convert(target, operand, node))
        back = Cast(operand.type, wide, span=span)
        changed = Binary(retype(operand.type, U1), Op.NE, back, operand, span=span)
        message = f"{value.dtype} value is not held exactly by {target}"
        for cond in (*(check.cond for check in Checks(back).conditions()), changed):
            self.out.append(self.failure(Check(cond, OverflowError, message), span))
        return wide

    def lower_operation(
        self,
        function: FunctionType,
        args: Sequence[Binding | None],
        node: ast.Call,
        pushed: list[tuple[FunctionType, OperationKey]],
    ) -> Lowered:
        """What a call lowers to: a printed name, built IR, or a body to expand with its arguments filled."""
        key = self.operation_key(function, args, node)
        version = key.route or operation.PRECISE
        self.refuse_whole_tensor(function, key, args, node)
        if (function, key) in self.operations:
            message = f"`{function.__qualname__}` calls itself with the same operands: a body cannot recurse"
            raise self.error(node, message)
        span = self.module.span(node)
        lowering = operation.lower_at(key, span)
        self.routes.append(
            Route(name=function.__qualname__, kind=operation.lowering_kind(key), text=operation.explain(key), span=span)
        )
        if isinstance(lowering, operation.Native):
            return self.printed(function.__qualname__, lowering.name, args, node, key.operands)
        if isinstance(lowering, operation.Built | AlignedLowering):
            return self.built(key, lowering, args, node)
        if (lowering.site, lowering.name) not in self.verified:
            operation.verify(lowering, span)
            self.verified.add((lowering.site, lowering.name))
        self.enter_body(function, key, version, pushed)
        module, definition = self.definition(lowering.site, lowering.name)
        self.bodies.add(definition)
        return module, definition, self.adopted_literals(module, definition, list(args), 0, node)

    def refuse_whole_tensor(
        self, function: FunctionType, key: OperationKey, args: Sequence[Binding | None], node: ast.Call
    ) -> None:
        """Refuse by name a function given a whole tensor where its rows are written for numbers."""
        if key.operands or not any(isinstance(arg, TensorVal) for arg in args):
            return
        try:
            resolved = operation.resolve(key)
        except operation.ShapeError:
            return
        typed_row = isinstance(resolved, operation.Body) and operation.names_operands(key)
        if isinstance(resolved, operation.Refused) or typed_row:
            raise self.function_of_tensor(function.__name__, node)

    def function_of_tensor(self, name: str, node: ast.AST) -> CaptureError:
        """The refusal of an elementwise function called on a whole tensor, with the 2 forms that work."""
        return self.error(
            node,
            f"`{name}` of a whole tensor is not built yet: a function takes the elements of a tile, as "
            f"`{name}(x[rows, cols])`, or one element in a loop over `items(n)`",
        )

    @staticmethod
    def left_fold(node: ast.Call) -> ast.Call:
        """`f(a, b, c)` as `f(f(a, b), c)`: a variadic operation is its binary form, folded from the left."""
        folded = located(ast.Call(node.func, node.args[:2], []), node)
        for operand in node.args[2:]:
            folded = located(ast.Call(node.func, [folded, operand], []), node)
        return folded

    def operation_key(
        self, function: FunctionType, args: Sequence[Binding | None], node: ast.Call | None = None
    ) -> OperationKey:
        """The signature of a call, in the version its `node` names with `method=`."""
        module, definition = self.definition_of_function(function)
        operands, plain = self.declared_operands(module, definition, args)
        typed = next((dtype for dtype in operands if not dtype.is_py and dtype not in (U1, PY_COMPLEX)), None)
        adopted = [dtype if keep else adopted_dtype(dtype, typed) for dtype, keep in zip(operands, plain, strict=True)]
        bound = {
            parameter.arg: arg.dtype
            for parameter, arg in zip(parameters(definition), args, strict=False)
            if isinstance(arg, TypeVal)
        }
        selectors = [i for i, (dtype, keep) in enumerate(zip(adopted, plain, strict=True)) if keep and dtype == PY_INT]
        types = [arg.type for arg in args if isinstance(arg, Expr)]
        kind = next(
            (
                container
                for container, held in ((operation.Container.TILE, TileType), (operation.Container.TENSOR, TensorType))
                if any(isinstance(found, held) for found in types)
            ),
            operation.Container.SCALAR,
        )
        key = operation.signature(
            function,
            self.target,
            adopted,
            binds=bound,
            inferred=self.inferred_types(definition, args, adopted),
            reproducibility=current_settings().numerics.reproducibility,
            selectors=selectors,
            kind=kind,
        )
        return self.on_version(function, key, node)

    def on_version(self, function: FunctionType, key: OperationKey, node: ast.Call | None) -> OperationKey:
        """`key` in the version in force."""
        named = self.asked.get(node) if node else None
        found = operation.on_route(key, self.version_in_force(function, node))
        if found is None and node is not None and named:
            has = " and ".join(f"`{name}`" for name in operation.available(key))
            operand = ", ".join(str(dtype) for dtype in key.operands)
            reason = f"`{function.__name__}` has no `{named}` version of {operand} on {self.target.arch}: it has {has}"
            raise self.error(node, reason, MethodNotImplemented)
        if node is not None and named:
            self.answered.add(node)
        return found or key

    def version_in_force(self, function: FunctionType, node: ast.Call | None) -> str:
        """The version a call takes: the one it names, else that of the body it is written in, else its own."""
        named = self.asked.get(node) if node else None
        return operation.version(function, named or (self.versions[-1] if self.versions else None))

    def declared_operands(
        self, module: Module, definition: ast.FunctionDef, args: Sequence[Binding | None]
    ) -> tuple[list[Dtype], list[bool]]:
        """The type of each operand of a call, and whether its parameter is a plain `int`."""
        annotations = [parameter.annotation for parameter in parameters(definition)]
        operands: list[Dtype] = []
        plain: list[bool] = []
        for index, arg in enumerate(args):
            if not isinstance(arg, Expr):
                continue
            annotation = annotations[index] if index < len(annotations) else None
            declared = self.declared_dtype(module, annotation) if arg.dtype.is_py and annotation is not None else None
            operands.append(declared or arg.dtype)
            plain.append(isinstance(annotation, ast.Name) and annotation.id == "int")
        return operands, plain

    @staticmethod
    def inferred_types(
        definition: ast.FunctionDef, args: Sequence[Binding | None], adopted: Sequence[Dtype]
    ) -> dict[str, Dtype]:
        """The type each bare type parameter takes from the operand that is annotated with it."""
        generic = generic_names(definition)
        typed = zip(
            (parameter for parameter, arg in zip(parameters(definition), args, strict=False) if isinstance(arg, Expr)),
            adopted,
            strict=False,
        )
        inferred: dict[str, Dtype] = {}
        for parameter, dtype in typed:
            if isinstance(parameter.annotation, ast.Name) and parameter.annotation.id in generic:
                inferred.setdefault(parameter.annotation.id, dtype)
        return inferred

    def element_binding(
        self, module: Module, param: ast.arg, value: Binding | None, wanted: set[str], site: Span
    ) -> tuple[str, Dtype] | None:
        """The type parameter that an argument binds through its annotation, with its dtype, or None."""
        annotation = param.annotation
        if annotation is None or len(members := union_members(annotation)) == 1:
            name = element_name(annotation)
            held = value.ref.type if isinstance(value, TensorVal) else value
            if name is None or name not in wanted or not isinstance(held, Expr | TypeVal | TensorType):
                return None
            dtype = held.dtype
            if dtype.part and isinstance(annotation, ast.Subscript) and module.sketch(annotation.value) is cfp:
                return name, dtype.part
            if isinstance(value, TensorVal) and isinstance(annotation, ast.Name):
                raise self.error(
                    site, f"parameter `{param.arg}` takes a {name}; expected a value, got a tensor: `{param.arg}`"
                )
            return name, dtype
        if value is None or not any(element_name(member) in wanted for member in members):
            return None
        for member in members:
            name = element_name(member)
            if isinstance(value, Expr) and value.dtype.is_py:
                if module.python_number(member) or (isinstance(member, ast.Name) and name in wanted):
                    return None
                continue
            if name not in wanted:
                continue
            head = module.sketch(member.value) if isinstance(member, ast.Subscript) else None
            if isinstance(value, TensorVal) and head is Tensor:
                return name, value.ref.type.dtype
            if isinstance(value, Expr) and isinstance(value.type, TileType) and head is Tile:
                return name, value.dtype
            if isinstance(value, Expr) and isinstance(value.type, Dtype | TileType) and isinstance(member, ast.Name):
                return name, value.dtype
        if isinstance(value, Expr) and any(self.names_number(module, member, value.dtype) for member in members):
            return None
        raise self.error(site, f"argument `{param.arg}` matches no member of `{ast.unparse(annotation)}`")

    @staticmethod
    def names_number(module: Module, member: ast.expr, kind: Dtype) -> bool:
        """Whether a union member is the number type `kind`, which binds no type parameter."""
        if isinstance(member, ast.Subscript):
            return False
        return is_sketch_type(sketch := module.sketch(member)) and from_sketch(sketch) == kind

    def math(self, fn: Fn, operands: Sequence[Expr], node: ast.AST) -> Expr:
        """An elementwise function over floats: operands broadcast, and literals adopt the others' type."""
        typed, args = self.elementwise(str(fn), operands, node)
        return Math(typed, fn, args, span=self.module.span(node))

    def printed(
        self,
        operation_name: str,
        name: str,
        args: Sequence[Binding | None],
        node: ast.AST,
        dtypes: tuple[Dtype, ...],
    ) -> Expr:
        """The intrinsic of a printed name, on operands of their common type or of the types of its key."""
        if not (name.startswith(LIBM_PREFIX) or name in catalog.BY_NAME or operation.declares(name)):
            reason = f"prints as `{name}` on {self.target.arch}, which the printer has no lowering for"
            raise self.error(node, f"`{operation_name}` {reason}")
        if any(arg is None for arg in args):
            reason = f"leaves out an argument that `{name}` takes"
            raise self.error(node, f"`{operation_name}` {reason}")
        if operation.declares(name) and not operation.lowers(self.target, name):
            dialect = operation.dialect_name(self.target)
            reason = f"the {dialect} printer has no spelling for `{name}`"
            instead = f"launch on a target whose printer spells `{operation_name}`, or use another form of it"
            raise self.error(node, f"`{operation_name}` cannot run on {self.target.arch}: {reason}; {instead}")
        values = [arg for arg in args if isinstance(arg, Expr)]
        if len(values) != len(args):
            raise self.error(node, f"`{name}` takes numbers")
        declared = operation.declares(name) and not name.startswith(LIBM_PREFIX)
        if declared and len(set(dtypes)) > 1:
            typed, operands = self.keyed(name, values, dtypes, node)
        else:
            typed, operands = self.elementwise(name, values, node, floats=None if declared else PRINTED_FLOATS)
        self.helper_barrier(name)
        return Intrinsic(typed, name, operands, span=self.module.span(node))

    def built(
        self,
        key: OperationKey,
        lowering: BuiltLowering | AlignedLowering,
        args: Sequence[Binding | None],
        node: ast.Call,
    ) -> Expr | Packed:
        """The IR that a built lowering makes of a call, from operands aligned and converted by its key."""
        if any(arg is not None and not isinstance(arg, Expr | TypeVal) for arg in args):
            whole = any(isinstance(arg, TensorVal) for arg in args)
            numbers = self.error(node, f"`{key.table.name}` takes numbers")
            raise self.function_of_tensor(key.table.name, node) if whole else numbers
        values = [arg for arg in args if isinstance(arg, Expr)]
        operands = tuple(self.coerce(v, dtype, node) for v, dtype in zip(values, key.operands, strict=True))
        shape = self.shape_of(operands, node) if operands else None
        services, span = _Services(self, node, key), self.module.span(node)
        match lowering:
            case AlignedLowering(build=build):
                slots = iter(operands)
                slotted = tuple(next(slots) if isinstance(arg, Expr) else None for arg in args)
                result = build(services, slotted, shape, span)
            case BuiltLowering(build=build):
                result = build(services, operands, shape, span)
        if isinstance(result, tuple):
            return Packed(result)
        expr = fold_expr(result)
        self.software_fallback(key, expr, operations(result, operands), node)
        return expr

    def software_fallback(self, key: OperationKey, expr: Expr, size: int, node: ast.AST) -> None:
        """Warn once when a GPU runs a function as at least as many software operations as the setting names."""
        settings = current_settings().warn
        warns = self.target.software_fallback_warns and settings.warn_software_fallback
        if isinstance(expr, Intrinsic) or not warns or self.operations:
            return
        if size < settings.software_fallback_min_instructions:
            return
        assert self.entry is not None
        kernel, anchor = self.entry
        message = (
            f"{key.table.name} on {key.operands[0]} has no native instruction on {self.target.arch}; it is emitted as "
            f"a sequence of {size} IR operations, a static count and not a measured time"
        )
        warn_once(
            kernel,
            self.target.arch,
            f"software-fallback:{key.table.name}",
            message,
            PerformanceWarning,
            self.module.span(node),
            anchor,
        )

    def elementwise(
        self, name: str, operands: Sequence[Expr], node: ast.AST, floats: Sequence[Dtype] | None = FLOATS
    ) -> tuple[Dtype | TileType, tuple[Expr, ...]]:
        """The result type and the operands, once broadcast and converted, of a function that takes `floats`."""
        dtype = operands[0].dtype
        for operand in operands[1:]:
            common = self.arith.common(dtype, operand.dtype)
            if common is None:
                got = ", ".join(str(o.dtype) for o in operands)
                raise self.error(node, f"dtype mismatch in `{name}`: {got}; convert one side with .to(...)")
            dtype = common
        self.computable(name, dtype, node)
        if floats is not None and dtype not in floats:
            needs = " or ".join(str(float_type) for float_type in floats)
            raise self.error(node, f"{name} needs {needs}, got {dtype}; convert with .to(T.f32)")
        shape = self.shape_of(operands, node)
        self.check_broadcast_effects(operands, shape, node)
        args = tuple(self.coerce(operand, dtype, node) for operand in operands)
        return shaped(dtype, shape), args

    def computable(self, name: str, dtype: Dtype, node: ast.AST) -> None:
        """Refuse a type that arithmetic does not compute in: a stored float or a complex value."""
        if not dtype.arithmetic:
            raise self.stored_only(name, dtype, node)
        if dtype.is_complex:
            raise self.error(node, f"{name} is not defined for complex values: {COMPLEX_TAKES}")

    def keyed(
        self, name: str, operands: Sequence[Expr], dtypes: tuple[Dtype, ...], node: ast.AST
    ) -> tuple[Dtype | TileType, tuple[Expr, ...]]:
        """The result type and the operands of a printed name, each converted to the dtype of its key."""
        for dtype in dtypes:
            self.computable(name, dtype, node)
        shape = self.shape_of(operands, node)
        self.check_broadcast_effects(operands, shape, node)
        args = tuple(self.coerce(operand, dtype, node) for operand, dtype in zip(operands, dtypes, strict=True))
        return shaped(dtypes[0], shape), args

    def shape_of(self, operands: Sequence[Expr], node: ast.AST | Span) -> tuple[int, ...] | None:
        """The tile shape that elementwise operands broadcast to, None when every operand is a scalar."""
        shape, kind = None, operands[0].type
        for operand in operands[1:]:
            shape = self.broadcast(kind, operand.type, node)
            kind = TileType(element_dtype(kind), shape) if shape is not None else kind
        if isinstance(operands[0].type, TileType) and shape is None:
            shape = operands[0].type.shape
        return shape
