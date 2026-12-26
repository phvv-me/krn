import ast
import logging
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Unpack

from .._internals import operation_source
from ..errors import ArgumentError, CaptureError, FormNotImplemented, Span
from ..facts.targets import Feature, Target
from ..frontend.memory import Space
from ..frontend.records import AUTO, storage_axes, storage_tag
from ..runtime.settings import current_settings, retained
from .binding import default_values, parameters
from .builder.arguments import derives, union_only, without_none
from .builder.inlining import assigned_names
from .builder.loops import Loops
from .builder.names import dotted, element_name, generic_names
from .builder.operators import BINOPS, annotation_head, head_name, union_members
from .builder.values import AUTO_VALUE, Binding, ConstValue, Inputs, OperationVal, Seq, StructVal, TensorVal, TypeVal
from .contract import NumericContract
from .dtypes import F32, F64, PY_BOOL, PY_FLOAT, PY_INT, U1, Dtype, from_sketch, is_sketch_type
from .elementwise import fold_locals
from .entry_checks import leading_checks
from .exceptions import LocalType, ReturnedDtype
from .exits import check_exits
from .ir import (
    Binary,
    Const,
    Dim,
    Expr,
    Handle,
    Kernel,
    Op,
    Param,
    ParamType,
    Raise,
    Select,
    StructType,
    TensorRef,
    TensorType,
    ascii_name,
)
from .lifetime import check_shared_lifetime, whole_groups
from .numerics import refuse_float64, refuse_float128
from .outside import is_repeatable
from .program.constants import WRITTEN
from .returns import ReturnedArray, ReturnGrammar
from .source import PY_NAMES, FieldDef, Location, Module, Role, StructDef, capture_sources, decorators
from .space import iteration_space, synchronizes, tile_uses
from .steps import waits
from .syntax import located, name_read
from .validity import walk
from .whole.arrays import lower_whole_arrays

log = logging.getLogger(__name__)


MEASURED = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)


TARGETS = tuple(Target.of(arch) for arch in ("sm_90a", "gfx942", "apple_m5", "avx512"))


def type_parameter(annotation: ast.expr) -> str | None:
    """The type parameter X of a parameter annotated `type[X]`, whose number type the call passes."""
    match annotation:
        case ast.Subscript(value=ast.Name(id="type"), slice=ast.Name(id=name)):
            return name
    return None


class Builder(Loops):
    """The IR of one kernel, built statement by statement from its source."""

    def kernel(self, definition: ast.FunctionDef) -> Kernel:
        definition = self.module.set_typed(definition)
        self.entry, self.entry_definition = (definition.name, self.module.span(definition)), definition
        self.assigned, self.function = assigned_names(definition), definition
        entry = [self.narrowed(definition, arg) for arg in parameters(definition)]
        self.types = self.bind_types(definition, entry)
        self.require(definition)
        params = tuple((arg.arg, kind) for arg in entry if (kind := self.bind(definition, arg)) is not None)
        params += tuple(self.operands)
        called = [self.env.get(arg.arg) for arg in parameters(definition)]
        self.entry_names = frozenset(name for name, _ in params)
        tensors = {n: t for n, t in params if isinstance(t, TensorType)}
        if (lowered := lower_whole_arrays(definition, self.module, tensors)) is not definition:
            definition = lowered
            self.assigned, self.function = assigned_names(definition), definition
        self.classify(definition, Role.ENTRY, next((self.env.get(arg.arg) for arg in parameters(definition)), None))
        self.check_returns(definition)
        self.check_none_returns(definition)
        grammar = ReturnGrammar(self.module, definition, tensors, self.dtype_arg)
        returned, handed = grammar.check(), grammar.handed()
        self.pending = frozenset(a.name for a in returned if a.dtype is None and a.name not in self.returned_dtypes)
        outputs = tuple(self.returned_array(definition, array, tensors) for array in returned)
        body = self.block(
            self.unreturned(definition, {array.name for array in returned}) if returned or handed else definition.body
        )
        if unsettled := [a.name for a in returned if a.name in self.pending]:
            raise self.error(
                definition,
                f"`{unsettled[0]}` never stores a typed value, so its element type is unknown; name it with dtype=",
            )
        self.untyped(
            definition,
            parameters(definition),
            default_values(definition),
            called,
            self.check_result(definition, handed, outputs),
        )
        errors = self.program_errors(definition.name)
        checks, body = leading_checks(body, errors)
        if not (self.item_loops or self.is_placed(body)):
            written = body
            body = self.whole_rows(written, ())
            if next(tile_uses(body), None) and not next(tile_uses(written), None) and not is_repeatable(body):
                raise FormNotImplemented(
                    self.module.span(definition), "a fold by many threads beside a change in place by one"
                )
        body = waits(body, self.shared_loops(), self.repeats_items, self.locals, self.updates)
        fails = not checks or any(isinstance(statement, Raise) for statement in walk(body))
        kernel = Kernel(
            ascii_name(definition.name),
            params,
            tuple(self.locals.values()),
            tuple(self.tiles.values()),
            tuple(self.shared),
            body,
            frozenset(self.written),
            self.tiled,
            self.module.span(definition),
            iteration_space(
                body,
                [(*loop, *grid) for loop, grid in zip(self.item_loops, self.item_grids, strict=True)],
                {name for name, _ in params},
                {h.name: h.shape for h in outputs},
            ),
            synchronizes(body),
            contract=NumericContract(reproducibility=current_settings().numerics.reproducibility),
            outputs=outputs,
            returns=handed,
            errors=errors if fails else None,
            checks=checks,
            captures=tuple(self.captures.values()),
            steps=tuple(self.steps),
            routes=tuple(self.routes),
            whole_warps=self.whole_warps,
            arch=self.target.arch,
            adopted=tuple(sorted(self.adopted, key=lambda pair: (pair[0], str(pair[1])))),
        )
        check_exits(kernel, tuple(self.joins))
        check_shared_lifetime(kernel, self.shared_first)
        return whole_groups(kernel)

    def extent_expr(self, node: ast.expr, tensors: Mapping[str, TensorType], span: Span) -> Expr:
        """A size of a returned array: arithmetic, min or max on constants and on tensor dimensions."""
        match node:
            case ast.Constant(value=int(value)):
                return Const(PY_INT, value, span=span)
            case ast.Subscript(
                value=ast.Attribute(attr="shape", value=ast.Name(id=param)), slice=ast.Constant(value=int(axis))
            ) if param in tensors and 0 <= axis < tensors[param].rank:
                return Dim(PY_INT, TensorRef((param,), tensors[param]), axis, span=span)
            case ast.BinOp(left=left, op=op, right=right) if isinstance(op, MEASURED):
                lhs, rhs = (self.extent_expr(each, tensors, span) for each in (left, right))
                return Binary(type=PY_INT, op=BINOPS[type(op)], lhs=lhs, rhs=rhs, span=span)
            case ast.Call(func=ast.Name(id=name), args=[left, right]) if name in ("min", "max"):
                first, second = (self.extent_expr(each, tensors, span) for each in (left, right))
                cond = Binary(type=U1, op=Op.LT if name == "min" else Op.GT, lhs=first, rhs=second, span=span)
                return Select(type=PY_INT, cond=cond, then=first, orelse=second, span=span)
        raise self.error(node, f"`{ast.unparse(node)}` is no size of a returned array: write `x.shape[k]` arithmetic")

    def returned_array(self, fn: ast.FunctionDef, returned: ReturnedArray, tensors: Mapping[str, TensorType]) -> Handle:
        """Bind an array the grammar admits as a global tensor of the body, its shape read from the inputs."""
        span = self.module.span(fn)
        self.names.add(returned.name)
        dtype = returned.dtype if returned.dtype is not None else self.returned_dtypes.get(returned.name, F32)
        shape = tuple(
            Const(PY_INT, extent, span=span)
            if isinstance(extent, int)
            else self.extent_expr(ast.parse(extent, mode="eval").body, tensors, span)
            if isinstance(extent, str)
            else Dim(PY_INT, TensorRef((extent[0],), tensors[extent[0]]), extent[1], span=span)
            for extent in returned.shape
        )
        self.env[returned.name] = TensorVal(TensorRef((returned.name,), TensorType(dtype, len(shape))))
        self.returned_shapes[returned.name] = shape
        return Handle(name=returned.name, dtype=dtype, shape=shape, space=Space.GLOBAL)

    def check_result(self, fn: ast.FunctionDef, handed: Sequence[str], outputs: Sequence[Handle]) -> Binding | None:
        """The result of a kernel, which its signature admits; a parameter it returns is one that it writes."""
        allocated = {
            h.name: TensorVal(TensorRef((h.name,), TensorType(self.returned_dtypes.get(h.name, h.dtype), len(h.shape))))
            for h in outputs
        }
        if not (names := handed or tuple(allocated)):
            return None
        for name in names:
            if name not in allocated and (name,) not in self.written:
                raise self.error(
                    fn.body[-1], f"`{name}` is returned but never written: a kernel returns the arrays it fills"
                )
        values = [allocated.get(name) or self.env[name] for name in names]
        result = values[0] if len(values) == 1 else Seq(tuple(values), "")
        if fn.returns is not None and (given := self.misfit(fn.returns, result)) is not None:
            declared = ast.unparse(fn.returns)
            raise self.error(fn.returns, f"`{fn.name}` returns `{declared}`, and its result is `{given}`")
        return result

    def unreturned(self, fn: ast.FunctionDef, names: Collection[str]) -> list[ast.stmt]:
        """The body without the allocations of the returned arrays and the final return."""
        return [
            s
            for s in fn.body[:-1]
            if not (isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id in names)
        ]

    def require(self, fn: ast.FunctionDef) -> None:
        """Fail the capture when the target lacks a feature named by `@requires(...)`."""
        for decorator in fn.decorator_list:
            if isinstance(decorator, ast.Call) and dotted(decorator.func) == "requires":
                needed = {Feature[a.attr] for a in decorator.args if isinstance(a, ast.Attribute)}
                if missing := needed - self.target.features:
                    capable = [t.name for t in TARGETS if needed <= t.features]
                    names = ", ".join(sorted(f.name for f in missing))
                    raise self.error(
                        decorator, f"target {self.target.name} lacks {names}; targets that have all: {capable}"
                    )

    def storage_tag(self, arg: ast.arg, definition: StructDef) -> type | None:
        if not (field := storage_tag(definition.name)):
            return None
        tag = self.consts.get(arg.arg, {}).get(field)
        if not isinstance(tag, type):
            raise self.error(arg, f"{definition.name}.{field} requires a storage type tag")
        return tag

    def struct_arguments(
        self, arg: ast.arg, definition: StructDef, types: dict[str, Dtype]
    ) -> list[tuple[ast.expr, Dtype]]:
        """Match generic arguments and the logical element independently of physical field order."""
        element, arguments = self.module.storage_arguments(arg, definition, self.storage_tag(arg, definition))
        if arguments and len(arguments) != len(definition.type_params):
            raise self.error(arg, f"{definition.name} needs {len(definition.type_params)} type arguments")
        pairs = [(a, types[p]) for a, p in zip(arguments, definition.type_params, strict=False)]
        if element is not None:
            field = next(field for field in definition.fields if field.name == "values")
            buffer = definition.module.resolve(field.annotation, types)
            if not isinstance(buffer, TensorType):
                raise self.error(arg, "storage requires a values tensor")
            pairs.append((element, buffer.dtype))
        return pairs

    def narrowed(self, fn: ast.FunctionDef, arg: ast.arg) -> ast.arg:
        """An entry parameter, its union annotation narrowed to the first member that its argument has."""
        if arg.arg in self.absent or (annotation := (arg := without_none(arg)).annotation) is None:
            return arg
        members = union_members(annotation)
        if len(members) < 2:
            return arg
        for member in members:
            if self.takes(fn, member, arg.arg):
                return located(ast.arg(arg=arg.arg, annotation=member), arg)
        raise self.error(
            arg,
            f"parameter `{arg.arg}` of `{fn.name}` is `{ast.unparse(annotation)}`, and its argument is "
            f"`{self.given(arg.arg)}`",
        )

    def takes(self, fn: ast.FunctionDef, member: ast.expr, name: str) -> bool:
        """Whether one member of a parameter's union names the kind of value that the call passes as `name`."""
        if name in self.callees:
            return annotation_head(member) in ("Kernel", "Callable")
        if name in self.structs:
            try:
                wanted = self.module.resolve(member)
                held = self.module.resolve(located(name_read(self.structs[name]), member))
            except CaptureError:
                return False
            return isinstance(wanted, StructDef) and isinstance(held, StructDef) and derives(held, wanted)
        if (number := self.number(name)) is not None:
            if isinstance(member, ast.Name) and member.id in PY_NAMES:
                kinds = {PY_INT: number.is_int, PY_FLOAT: number.is_float or number.is_int, PY_BOOL: number == U1}
                return number == PY_NAMES[member.id] or (kinds[PY_NAMES[member.id]] and not number.is_py)
            sketch = self.module.sketch(member)
            return is_sketch_type(sketch) and (number.is_py or from_sketch(sketch) == number)
        dtype = self.dtypes.get(name)
        return dtype is not None and self.names_tensor(self.module, fn, member, dtype, self.ranks.get(name))

    def bind_types(self, fn: ast.FunctionDef, entry: Sequence[ast.arg]) -> dict[str, Dtype]:
        """Bind the type parameters of `fn` from the arguments, each read through its annotation in `entry`."""
        wanted = generic_names(fn)
        for name in sorted(self.type_arguments.keys() - wanted):
            named = ", ".join(sorted(wanted)) or "none"
            raise self.error(
                fn,
                f"`{name}` is not a type parameter of `{fn.name}`, so the call cannot bind it by keyword; its type "
                f"parameters are {named}",
            )
        bound: dict[str, Dtype] = dict(self.type_arguments)
        for arg in entry:
            annotation = arg.annotation
            if annotation is None or arg.arg in self.absent:
                continue
            head = name_read(self.structs[arg.arg]) if arg.arg in self.structs else head_name(annotation)
            found = self.module.lookup(head.id) if isinstance(head, ast.Name) else None
            pairs: list[tuple[str | None, Dtype | None]]
            if found and isinstance(found[1], ast.ClassDef) and "struct" in decorators(found[1]):
                definition = found[0].struct(found[1])
                types = self.struct_types(arg, definition)
                pairs = [
                    (a.id if isinstance(a, ast.Name) else None, dtype)
                    for a, dtype in self.struct_arguments(arg, definition, types)
                ]
            else:
                pairs = [(element_name(annotation), self.element_arg(arg.arg))]
            for name, dtype in pairs:
                if name is None or name not in wanted or dtype is None:
                    continue
                if bound.setdefault(name, dtype) != dtype:
                    raise self.error(arg, f"type parameter `{name}` is {bound[name]} and `{arg.arg}` is {dtype}")
                self.check_bound(self.module, fn, arg, name, dtype, self.module.span(arg))
        for param in fn.type_params:
            if isinstance(param, ast.TypeVar) and param.name not in bound and param.default_value is not None:
                if not is_sketch_type(default := self.module.sketch(param.default_value)):
                    raise self.error(param, f"the default of type parameter `{param.name}` is not a number type")
                bound[param.name] = from_sketch(default)
        if unbound := wanted - bound.keys() - union_only(fn):
            raise self.error(
                fn, f"type parameter `{min(unbound)}` is unbound; pass dtypes={{...}} for the tensors it types"
            )
        return bound

    def struct_types(self, arg: ast.arg, definition: StructDef) -> dict[str, Dtype]:
        """The dtype of each parameter of a struct: that of its typed fields, which agree."""
        bound: dict[str, Dtype] = {}
        fields: dict[str, str] = {}
        for field in definition.fields:
            if (
                not definition.folds(field)
                and isinstance(field.annotation, ast.Subscript)
                and getattr(definition.module.sketch(field.annotation.value), "__name__", None)
                not in ("Vector", "Matrix", "Tensor3", "Tensor")
            ):
                continue
            name = element_name(field.annotation)
            if name not in definition.type_params:
                continue
            assert name is not None
            fields.setdefault(name, field.name)
            if definition.folds(field):
                binding = self.const_field(arg, definition, field)
                dtype = binding.dtype if isinstance(binding, TypeVal) else None
            else:
                dtype = self.dtypes.get(f"{arg.arg}.{field.name}")
            if dtype is not None:
                if name in bound and bound[name] != dtype:
                    raise self.error(
                        arg,
                        f"struct parameter `{name}` disagrees: {arg.arg}.{fields[name]} is {bound[name]} "
                        f"and {arg.arg}.{field.name} is {dtype}",
                    )
                if name not in bound:
                    fields[name] = field.name
                bound[name] = dtype
        for name in definition.type_params:
            if name not in bound:
                field = fields.get(name, name)
                raise self.error(arg, f"struct parameter `{name}` is unbound; pass dtypes={{'{arg.arg}.{field}': ...}}")
        return bound

    def bind(self, fn: ast.FunctionDef, arg: ast.arg) -> ParamType | None:
        span = self.module.span(arg)
        self.names.add(arg.arg)
        if arg.arg in self.absent:
            self.bind_absent(fn, arg, arg)
            return None
        if isinstance(self.env.get(arg.arg), OperationVal):
            return None
        if (callee := self.callees.get(arg.arg)) is not None:
            self.bind_callee(arg, callee)
            return None
        if annotation_head(arg.annotation) == "Method":
            self.bind_version(arg)
            return None
        if arg.arg in self.structs:
            annotation: ast.expr = located(name_read(self.structs[arg.arg]), arg)
        elif arg.annotation is None:
            return self.infer(arg, span)
        elif (bound := type_parameter(arg.annotation)) is not None:
            self.env[arg.arg] = TypeVal(self.types[bound])
            return None
        else:
            annotation = arg.annotation
        match self.module.resolve(annotation, self.types):
            case Dtype() as dtype:
                if dtype == PY_FLOAT and F64 not in self.target.storage:
                    dtype = F32
                return self.scalar_entry(arg, dtype, span)
            case TensorType() as tensor:
                if (rank := self.ranks.get(arg.arg, tensor.rank)) != tensor.rank:
                    raise self.error(
                        arg,
                        f"parameter `{arg.arg}` of `{fn.name}` is `{ast.unparse(annotation)}`, and its argument has "
                        f"{rank} axes",
                        ArgumentError,
                    )
                self.env[arg.arg] = TensorVal(TensorRef((arg.arg,), tensor))
                return tensor
            case StructDef() as definition:
                return self.bind_struct(arg, definition)

    def bind_struct(self, arg: ast.arg, definition: StructDef) -> StructType:
        self.env[arg.arg], kind = self.struct_value(arg, definition, self.module, self.types)
        return kind

    def struct_value(
        self, arg: ast.arg, definition: StructDef, module: Module, outer: Mapping[str, Dtype]
    ) -> tuple[StructVal, StructType]:
        """A struct the launch passes and its runtime fields.

        `arg` is named by its path from the parameter, such as `rewrite.tables`, and `module` and `outer` read its
        annotation."""
        types = self.struct_types(arg, definition)
        for annotation, actual in self.struct_arguments(arg, definition, types):
            declared = module.dtype(annotation, outer)
            if declared != actual:
                raise self.error(
                    arg,
                    f"parameter {arg.arg} is {definition.name}[{actual}], "
                    f"the kernel declares {definition.name}[{declared}]",
                )
        values: dict[str, Binding] = {}
        runtime: list[tuple[str, ParamType]] = []
        for field in definition.fields:
            path = (*arg.arg.split("."), field.name)
            if definition.folds(field):
                values[field.name] = self.const_field(arg, definition, field)
                continue
            resolved = definition.module.resolve(field.annotation, types)
            if resolved == PY_FLOAT and F64 not in self.target.storage:
                resolved = F32
            if isinstance(resolved, Dtype):
                key = ".".join(path)
                if resolved == PY_INT and type(self.values.get(key)) is int:
                    values[field.name] = Const(PY_INT, self.values[key], span=field.span, argument=key)
                else:
                    values[field.name] = Param(resolved, path, span=field.span)
                runtime.append((field.name, resolved))
            elif isinstance(resolved, TensorType):
                values[field.name] = TensorVal(TensorRef(path, resolved))
                runtime.append((field.name, resolved))
            else:
                inner = located(ast.arg(arg=".".join(path), annotation=field.annotation), arg)
                held = located(ast.Name(id=self.structs.get(inner.arg, resolved.name), ctx=ast.Load()), arg)
                actual = definition.module.resolve(held)
                assert isinstance(actual, StructDef)
                values[field.name], nested = self.struct_value(inner, actual, definition.module, types)
                runtime.append((field.name, nested))
        tag = self.storage_tag(arg, definition)
        key = (definition.span, tuple(types[p] for p in definition.type_params), tag, tuple(runtime))
        if key not in self.specializations:
            name = "_".join((definition.name, *(str(types[p]) for p in definition.type_params)))
            logical = None
            if axes := storage_axes(definition.name):
                buffer = values["values"]
                if not isinstance(buffer, TensorVal) or not all(isinstance(values[axis], Expr) for axis in axes):
                    raise self.error(arg, "storage needs a values tensor and scalar extents")
                storage = definition.name if tag is None else f"{definition.name}[{tag.__name__}]"
                logical = TensorType(buffer.ref.type.dtype, len(axes), storage)
            self.specializations[key] = StructType(self.fresh(name), tuple(runtime), logical)
        return StructVal(definition, values, types), self.specializations[key]

    def const_field(self, arg: ast.arg, definition: StructDef, field: FieldDef) -> Binding:
        """A folded field, from the caller or its default: a `Const`, a `TypeVal` or `AUTO`."""
        supplied = self.consts.get(arg.arg, {})
        if field.name in supplied:
            value = supplied[field.name]
        elif field.default is not None:
            value = definition.module.evaluate(field.default)
        else:
            hint = f"consts={{{arg.arg!r}: {{{field.name!r}: ...}}}}"
            raise self.error(arg, f"missing field `{definition.name}.{field.name}`, which has no default; pass {hint}")
        if value is AUTO or value is None:
            return AUTO_VALUE
        if typed := self.typed(value, arg):
            return typed
        return self.number_field(arg, f"{definition.name}.{field.name}", field, value)

    def number_field(self, arg: ast.arg, name: str, field: FieldDef, value: ConstValue) -> Const:
        """A bool or number field's value as a constant."""
        if field.is_bool != isinstance(value, bool):
            raise self.error(arg, f"field `{name}` is {ast.unparse(field.annotation)}, but its value is {value!r}")
        if isinstance(value, bool):
            return Const(U1, value, span=field.span)
        if isinstance(value, int | float) and field.is_float:
            return self.float_field(arg, name, field, value)
        if type(value) is int:
            return Const(PY_INT, value, span=field.span)
        refused = "its value is" if isinstance(value, float) else "a kernel cannot use"
        raise self.error(arg, f"field `{name}` is {ast.unparse(field.annotation)}, and {refused} {value!r}")

    def float_field(self, arg: ast.arg, name: str, field: FieldDef, value: int | float) -> Const:
        """A float field's value as a constant: a float, or an int that a float holds exactly."""
        try:
            exact = float(value) == value
        except OverflowError:
            exact = False
        if not exact:
            raise self.error(arg, f"field `{name}` is float, and {value} is not exact as one; pass a float")
        return Const(PY_FLOAT, float(value), span=field.span)


@retained
def capture(path: Path | str, name: str, **inputs: Unpack[Inputs]) -> Kernel:
    """The IR of the `@kernel` function `name` in the file at `path`, for the target of `inputs`."""
    builder, kernel = _captured(Module.read(Path(path)), name, inputs)
    refuse_float64(kernel, builder.target)
    refuse_float128(kernel, builder.target)
    return fold_locals(kernel)


@capture_sources()
def _captured(module: Module, name: str, inputs: Inputs) -> tuple[Builder, Kernel]:
    """The builder of `name` after its capture, once the types of its locals settle, and the kernel."""
    found: dict[str, Dtype] = {}
    locals_found: dict[Span, Dtype] = {}
    definition = definition_of(module, name, inputs.get("site"))
    while True:
        builder = Builder(module, inputs)
        builder.returned_dtypes, builder.local_types = dict(found), dict(locals_found)
        try:
            return builder, builder.kernel(definition)
        except ReturnedDtype as typed:
            assert typed.name not in found, f"`{typed.name}` was typed twice, so its store did not settle its type"
            found[typed.name] = typed.dtype
        except LocalType as typed:
            assert typed.site not in locals_found, f"the local at {typed.site} was typed twice"
            locals_found[typed.site] = typed.dtype


def definition_of(module: Module, name: str, site: Location | None) -> ast.FunctionDef:
    """The kernel `name` of `module`: a step that the compiler wrote, the body at `site`, or by name."""
    if name in WRITTEN:
        return WRITTEN[name]
    if site is None or "." in name:
        return module.kernel(name)
    return module.kernel_definition(operation_source.definition_at(site, name)[1], name, specialized=True)


def roles(path: Path | str, name: str, **inputs: Unpack[Inputs]) -> dict[str, frozenset[Role]]:
    """The roles each function played in the capture of `name`."""
    builder, _ = _captured(Module.read(Path(path)), name, inputs)
    return {function: frozenset(found) for function, found in builder.roles.items()}
