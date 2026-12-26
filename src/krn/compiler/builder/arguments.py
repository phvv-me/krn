import ast
from collections.abc import Collection, Iterator, Mapping, Sequence
from functools import lru_cache
from types import FunctionType

from ..._internals import operation, operation_source
from ...constants import SYNTAX
from ...errors import ArgumentError, CaptureError, SignatureWarning, Span
from ...frontend.tensor import Tensor
from ...frontend.tile import Tile
from ...runtime.settings import current_settings
from ...types.method import VERSIONS
from ...types.numbers.floating import FloatingPoint
from ...types.numbers.integer import sint, uint
from ..binding import own_nodes, parameters, walked
from ..blocks import DeclaredTile, alias_refusal, is_library, tile_annotation
from ..dtypes import F32, F64, PY_BOOL, PY_FLOAT, PY_INT, U1, Dtype, from_sketch, is_sketch_type, to_sketch
from ..ir import Cast, Const, Expr, Param, ParamType, TensorRef, TensorType, TileType
from ..performance import warn_once
from ..signature import effects_of
from ..source import (
    ANONYMOUS,
    KERNEL_DECORATORS,
    TENSOR_RANKS,
    Module,
    Resolved,
    Role,
    StructDef,
    decorators,
    slice_args,
)
from ..syntax import located
from .instructions import Instructions
from .names import dotted, element_name, generic_names
from .operators import annotation_head, bound_classes, head_name, union_members
from .sequences import names_none
from .values import (
    ABSENT,
    WHAT,
    Absent,
    Binding,
    FunctionVal,
    OperationVal,
    Packed,
    Seq,
    StructVal,
    TensorVal,
    TypeVal,
    VersionVal,
)

BOUND_WORDS = {
    "FloatingPoint": "float",
    "fp": "float",
    "Integer": "integer",
    "Ordered": "integer or float",
    "N": "natural (unsigned integer)",
    "Z": "integer",
    "R": "real (float or integer)",
    "C": "complex, float or integer",
    "B": "boolean",
}


HELD_HEADS = frozenset({"tuple", "list", "Kernel", "Callable", "Method", "type"})


RANK_NAMES = {1: "Vector", 2: "Matrix"}


PY_SPELLED = {PY_INT: "int", PY_FLOAT: "float", PY_BOOL: "bool"}


def without_none(arg: ast.arg) -> ast.arg:
    """Drop the `None` member of a parameter's union, leaving the annotation of a passed value.

    `arg` itself where its annotation names no None beside another type."""
    if not isinstance(arg.annotation, ast.BinOp):
        return arg
    written = union_members(arg.annotation)
    members = [member for member in written if not names_none(member)]
    if not members or len(members) == len(written):
        return arg
    annotation = members[0]
    for member in members[1:]:
        annotation = located(ast.BinOp(annotation, ast.BitOr(), member), arg)
    return located(ast.arg(arg=arg.arg, annotation=annotation), arg)


def is_generic_union(fn: ast.FunctionDef, annotation: ast.expr | None) -> bool:
    """Whether an annotation is a union with a type parameter of `fn`, whose argument is bound as it is."""
    if annotation is None or len(members := union_members(annotation)) == 1:
        return False
    return any(element_name(member) in generic_names(fn) for member in members)


@lru_cache(maxsize=SYNTAX)
def union_only(fn: ast.FunctionDef) -> set[str]:
    """The names `fn` writes only inside unions of its parameters, which may bind nothing in a call."""
    alone: set[str] = set()
    mixed: set[str] = set()
    for param in (*parameters(fn), fn.args.vararg):
        if param is not None and (annotation := without_none(param).annotation) is not None:
            names = {node.id for node in ast.walk(annotation) if isinstance(node, ast.Name)}
            (mixed if len(union_members(annotation)) > 1 else alone).update(names)
    return mixed - alone


def derives(definition: StructDef | None, base: StructDef) -> bool:
    """Whether a struct is `base` or inherits from it."""
    while definition is not None:
        if (definition.name, definition.span) == (base.name, base.span):
            return True
        definition = definition.base
    return False


@lru_cache(maxsize=SYNTAX)
def _doing(fn: ast.FunctionDef) -> tuple[bool, Collection[str], Collection[str]]:
    """Whether the text of `fn` itself writes memory, the names in it, and those that it calls or calls a method of."""
    found, stores = walked(fn), (ast.AugAssign, ast.Raise)
    names = dict.fromkeys(each.id for each in found if isinstance(each, ast.Name))
    paths = [path for each in found if isinstance(each, ast.Call) and (path := dotted(each.func))]
    writes = any(isinstance(each, stores) for each in found) or any(
        isinstance(each, ast.Subscript) and isinstance(each.ctx, ast.Store) for each in found
    )
    synced = any(path.startswith("atomic.") or path.endswith(".sync") for path in paths)
    return writes or synced, names, dict.fromkeys(path.split(".")[0] for path in paths)


def own_returns(fn: ast.FunctionDef) -> Iterator[ast.Return]:
    """The `return` statements of `fn`, leaving out those of the functions and classes it defines."""
    return (node for node in own_nodes(fn) if isinstance(node, ast.Return))


COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def stored_in(nodes: Collection[ast.AST]) -> list[ast.Name]:
    """The names that `nodes` store, except those of a comprehension, which has a scope of its own."""
    comprehended = {id(n) for c in nodes if isinstance(c, COMPREHENSIONS) for n in ast.walk(c)}
    return [n for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and id(n) not in comprehended]


@lru_cache(maxsize=SYNTAX)
def loop_stored(fn: ast.FunctionDef) -> dict[str, ast.Name]:
    """The names that `fn` stores inside a loop, which carries them, each with its first such store."""
    first: dict[str, ast.Name] = {}
    for loop in own_nodes(fn):
        if isinstance(loop, ast.For | ast.While):
            head = loop.target if isinstance(loop, ast.For) else loop.test
            for name in stored_in([*own_nodes(loop), *ast.walk(head)]):
                first[name.id] = min(first.get(name.id, name), name, key=lambda n: (n.lineno, n.col_offset))
    return first


class Arguments(Instructions):
    """How an argument binds to a parameter, and what type each one gives."""

    def classify(self, fn: ast.FunctionDef, role: Role, first: Binding | None, owner: StructVal | None = None) -> None:
        """Record how `fn` is used, and whether its first parameter, a struct of settings, configures it."""
        found = self.roles[f"{owner.definition.name}.{fn.name}" if owner else fn.name]
        found.add(role)
        if isinstance(first, StructVal) and any(first.definition.folds(field) for field in first.definition.fields):
            found.add(Role.CONFIGURED)

    def bind_absent(self, fn: ast.FunctionDef, param: ast.arg, at: ast.AST | Span) -> None:
        """Bind a parameter whose argument is None, which an annotation with a `None` member alone admits."""
        if param.annotation is not None and without_none(param) is param:
            declared = ast.unparse(param.annotation)
            raise self.error(
                at,
                f"parameter `{param.arg}` of `{fn.name}` is `{declared}`, and its argument is None. Instead: pass a "
                f"value, or make the operand optional as `{param.arg}: {declared} | None` and read it under "
                f"`if {param.arg} is not None:`",
            )
        self.env[param.arg] = ABSENT

    def names_tensor(
        self, module: Module, fn: ast.FunctionDef, member: ast.expr, dtype: Dtype, rank: int | None
    ) -> bool:
        """Whether an annotation names a tensor of `rank` axes, any for None, that holds `dtype`."""
        if not isinstance(member, ast.Subscript):
            return False
        kind = getattr(module.sketch(member.value), "__name__", None)
        if kind not in ("Tensor", *TENSOR_RANKS):
            return False
        args = slice_args(member.slice)
        if rank not in (None, TENSOR_RANKS[kind] if kind in TENSOR_RANKS else module.rank(args, member)):
            return False
        element = args[0]
        for param in fn.type_params:
            if isinstance(param, ast.TypeVar) and isinstance(element, ast.Name) and param.name == element.id:
                return self.admits(module, param, dtype)
        return is_sketch_type(sketch := module.sketch(element)) and from_sketch(sketch) == dtype

    def number(self, name: str) -> Dtype | None:
        """The type of the number the call passes as `name`, typed or Python; None for anything else."""
        if (typed := self.numbers.get(name)) is not None:
            return typed
        kind = self.dtypes.get(name)
        return kind if kind is not None and kind.is_py else None

    def given(self, name: str) -> str:
        """The type of the argument the call passes as `name`, as an annotation, before anything is bound."""
        if name in self.callees:
            return "Kernel"
        if name in self.structs:
            return self.structs[name]
        if (number := self.number(name)) is not None:
            return PY_SPELLED.get(number, str(number))
        if (dtype := self.dtypes.get(name)) is None:
            return "None"
        rank = self.ranks.get(name)
        return f"{RANK_NAMES[rank]}[{dtype}]" if rank in RANK_NAMES else f"Tensor[{dtype}, T.L[{rank}]]"

    def bind_version(self, arg: ast.arg) -> None:
        """Bind a `T.Method` argument, which the capture reads: each version is a kernel of its own."""
        if (named := self.methods.get(arg.arg, "")) not in VERSIONS:
            known = ", ".join(f'"{name}"' for name in VERSIONS)
            reason = f'`{arg.arg}` takes a version of `krn.math`\'s functions, {known}, and "{named}" is none of them'
            raise self.error(arg, reason, ArgumentError)
        self.env[arg.arg] = VersionVal(named)

    def untyped(
        self,
        fn: ast.FunctionDef,
        params: Sequence[ast.arg],
        defaults: Sequence[ast.expr | None],
        called: Sequence[Binding | None],
        result: Binding | None,
    ) -> None:
        """Warn once of a kernel with untyped parameters or result, and show the signature this call gives.

        A parameter with a default takes the default's type, a variant its parent's types and a method's receiver its
        class, so none of those is asked for one."""
        marks = set(decorators(fn))
        unnamed = [
            param.annotation is None and default is None and param.arg != "self"
            for param, default in zip(params, defaults, strict=True)
        ]
        returned = fn.returns is None and result is not None
        if "on" in marks or not KERNEL_DECORATORS & marks or not (any(unnamed) or returned):
            return
        items = [
            f"{param.arg}: {self.spelled(value)}" if missing else ast.unparse(param)
            for param, missing, value in zip(params, unnamed, called, strict=True)
        ]
        returns = self.spelled(result) if fn.returns is None else ast.unparse(fn.returns)
        what = f"{fn.name}({', '.join(items)}) -> {returns}"
        span = self.module.span(fn)
        warn_once(fn.name, self.target.arch, f"untyped:{what}", f"untyped signature `{what}`", SignatureWarning, span)

    def spelled(self, value: Binding | None) -> str:
        """The annotation that names the type of a value."""
        match value:
            case TensorVal(ref=TensorRef(type=TensorType(dtype=dtype, rank=rank))):
                return f"{RANK_NAMES[rank]}[{dtype}]" if rank in RANK_NAMES else f"Tensor[{dtype}, T.L[{rank}]]"
            case StructVal(definition=definition, types=types):
                bound = ", ".join(str(types[name]) for name in definition.type_params if name in types)
                return f"{definition.name}[{bound}]" if bound else definition.name
            case Seq(items=items, name="list"):
                return f"list[{' | '.join(dict.fromkeys(self.spelled(item) for item in items))}]"
            case Seq(items=items) | Packed(items=items):
                members = [self.spelled(item) for item in items]
                uniform = len(members) > 2 and len(set(members)) == 1
                return f"tuple[{members[0]}, ...]" if uniform else f"tuple[{', '.join(members)}]"
            case FunctionVal() | OperationVal():
                return "Kernel"
            case VersionVal():
                return "T.Method"
            case TypeVal(dtype=dtype):
                return f"type[{dtype}]"
            case Absent():
                return "None"
            case Const(dtype=dtype) if dtype in PY_SPELLED:
                return PY_SPELLED[dtype]
            case Expr(type=TileType()):
                return f"Tile[{value.dtype}]"
            case Expr():
                return "bool" if value.type == U1 else str(value.type)
        return "None" if value is None else WHAT.get(type(value), type(value).__name__)

    def infer(self, arg: ast.arg, span: Span) -> ParamType | None:
        """The type an unannotated entry parameter takes from its argument, or None for a folded bool.

        A tensor gives its element type and rank, a Python number a runtime scalar of its kind, and a typed number
        (`np.uint32(7)`, `T.u32(7)`) a scalar of its type."""
        if (number := self.numbers.get(arg.arg)) is not None:
            return self.scalar_entry(arg, number, span)
        if (kind := self.dtypes.get(arg.arg)) is None:
            raise self.error(
                arg,
                f"parameter `{arg.arg}` needs a type annotation: its argument is not a NumPy array, a device tensor, a "
                "struct or a Python number, so it has no type to infer. Give krn.debug.capture a sample argument of "
                "its type, or dtypes= and ranks= for it",
            )
        if kind.is_py:
            return self.scalar_entry(arg, F32 if kind == PY_FLOAT and F64 not in self.target.storage else kind, span)
        try:
            rank = self.ranks[arg.arg]
        except KeyError:
            raise self.error(
                arg,
                f"parameter `{arg.arg}` is an array of {kind} with no rank, so it has no type to infer. Pass ranks= "
                f"with the rank of `{arg.arg}`, as ranks={{{arg.arg!r}: 1}} for a vector, or a sample argument of its "
                "type",
            ) from None
        tensor = TensorType(kind, rank)
        self.env[arg.arg] = TensorVal(TensorRef((arg.arg,), tensor))
        return tensor

    def scalar_entry(self, arg: ast.arg, dtype: Dtype, span: Span) -> Dtype | None:
        """Bind a scalar entry parameter and give the type it is passed as, None for a folded bool."""
        self.env[arg.arg] = binding = self.scalar_param(arg, dtype, span)
        if dtype != PY_BOOL:
            return dtype
        return None if isinstance(binding, Const) else U1

    def scalar_param(self, arg: ast.arg, dtype: Dtype, span: Span) -> Binding:
        """A runtime operand, or a constant where the call keys its value.

        That is a bool always, and an int that a constant place of the kernel read (a tile extent, a range step)."""
        keyed = self.values.get(arg.arg)
        if dtype == PY_INT and type(keyed) is int and not self.assigned[arg.arg]:
            return Const(PY_INT, keyed, span=span, argument=arg.arg)
        if dtype == PY_BOOL and type(keyed) is bool and not self.assigned[arg.arg]:
            return Const(U1, keyed, span=span)
        return Param(U1 if dtype == PY_BOOL else dtype, (arg.arg,), span=span)

    def routed_definition(
        self, module: Module, node: ast.Call, fn: ast.FunctionDef, args: list[Binding | None]
    ) -> tuple[Module, ast.FunctionDef] | None:
        """The specialization that a called `@kernel` helper routes to here, or None for its own definition."""
        if not isinstance(node.func, ast.Name):
            return None
        callee = module.known(node.func.id) or module.namespace.get(node.func.id)
        function = getattr(callee, "fn", None)
        if not isinstance(function, FunctionType) or not operation.routed(function):
            return None
        wanted = {param.__name__ for param in function.__type_params__}
        binds: dict[str, Dtype] = {}
        for param, value in zip(parameters(fn), args, strict=False):
            if value is not None and (
                bound := self.element_binding(module, param, value, wanted, self.module.span(node))
            ):
                binds.setdefault(bound[0], bound[1])
        ranks = {
            param.arg: value.ref.type.rank if isinstance(value, TensorVal) else len(value.shape)
            for param, value in zip(parameters(fn), args, strict=False)
            if isinstance(value, TensorVal) or (isinstance(value, Expr) and isinstance(value.type, TileType))
        }
        body = operation.kernel_route(function, self.target, binds, current_settings().numerics.reproducibility, ranks)
        return None if body is None else operation_source.definition_at(body.site, body.name)

    def type_bindings(
        self, module: Module, fn: ast.FunctionDef, param: ast.arg, value: Binding | None, wanted: set[str], site: Span
    ) -> Iterator[tuple[str, Dtype]]:
        """Each type parameter of `fn` an argument binds through its annotation, with the dtype it binds.

        That is one for a number, a tile or a tensor, and one for each type argument of a storage class. A storage, a
        sequence or a tensor reads a union through the first member it has."""
        members = union_members(param.annotation) if param.annotation is not None else []
        if len(members) > 1 and isinstance(value, StructVal | Seq | Packed | TensorVal):
            if (named := next((m for m in members if self.has(module, fn, m, value)), None)) is not None:
                chosen = located(ast.arg(arg=param.arg, annotation=named), param)
                for part, item in self.typed_members(chosen, value):
                    yield from self.type_bindings(module, fn, part, item, wanted, site)
        elif not isinstance(value, StructVal):
            if (bound := self.element_binding(module, param, value, wanted, site)) is not None:
                yield bound
        elif isinstance(param.annotation, ast.Subscript):
            held = value.definition.type_params
            for written, name in zip(slice_args(param.annotation.slice), held, strict=False):
                if isinstance(written, ast.Name) and written.id in wanted and name in value.types:
                    yield written.id, value.types[name]

    def has(self, module: Module, fn: ast.FunctionDef, member: ast.expr, value: Binding) -> bool:
        """Whether a value is what a member of a union names: a storage class, a sequence or a tensor."""
        match value:
            case StructVal(definition=definition):
                try:
                    wanted = module.resolve(member)
                except CaptureError:
                    return False
                return isinstance(wanted, StructDef) and derives(definition, wanted)
            case Seq() | Packed():
                return annotation_head(member) in ("tuple", "list")
            case TensorVal(ref=TensorRef(type=TensorType(dtype=dtype, rank=rank))):
                return self.names_tensor(module, fn, member, dtype, rank)
        return False

    def check_bound(
        self, module: Module, fn: ast.FunctionDef, param: ast.arg, name: str, dtype: Dtype, site: Span
    ) -> None:
        """Refuse an argument whose number type the bound of its type parameter excludes."""
        typevar = next(p for p in fn.type_params if isinstance(p, ast.TypeVar) and p.name == name)
        if typevar.bound is None or self.admits(module, typevar, dtype):
            return
        members = union_members(typevar.bound)
        bounds = bound_classes(module, members)
        written = [ast.unparse(member) for member in members]
        if None in bounds:
            raise self.error(
                module.span(typevar.bound),
                f"`{name}` is bound to `{ast.unparse(typevar.bound)}`, a name this file does not define; the number "
                "types are in `krn.types`, as `from krn import types as T` and `T.fp`",
            )
        admitted = " or ".join(BOUND_WORDS.get(text.rpartition(".")[2], text) for text in written)
        named = [str(from_sketch(bound)) for bound in bounds if is_sketch_type(bound)]
        hint = (
            named[0]
            if named
            else "f32"
            if any(isinstance(bound, type) and issubclass(bound, FloatingPoint) for bound in bounds)
            else "u32"
            if uint in bounds and sint not in bounds
            else "u1"
            if set(bounds) <= {bool, to_sketch(U1)}
            else "i32"
        )
        bound = ast.unparse(typevar.bound)
        takes = bound if name.startswith(ANONYMOUS) else f"{name} bound to {bound}"
        raise self.error(
            site,
            f"{fn.name} takes {param.arg}: {takes}, which admits {admitted} types "
            f"only; the argument is {dtype}. Instead: {self.complex_remedy(dtype) or f'convert it with .to(T.{hint})'}",
        )

    @staticmethod
    def complex_remedy(dtype: Dtype) -> str:
        """What to do with a complex argument that a function does not take, or "" for any other type."""
        if not dtype.is_complex:
            return ""
        if not dtype.arithmetic:
            return "convert it with .to(T.c64), since a stored type computes nothing"
        return "pass its .real, its .imag or abs of it, which say which real number is meant"

    def expanded_types(
        self,
        module: Module,
        fn: ast.FunctionDef,
        given: list[tuple[ast.arg, Binding | None]],
        owner: StructVal | None,
        site: Span,
    ) -> dict[str, Dtype]:
        """The dtype of each type parameter in an expanded function: that of its arguments, or of its class."""
        wanted = generic_names(fn)
        types = {name: dtype for name, dtype in owner.types.items() if name not in wanted} if owner else {}
        members = [
            member
            for param, value in given
            if not isinstance(value, Absent)
            for member in self.typed_members(param, value)
        ]
        bound = [
            (param, pair)
            for param, value in members
            for pair in self.type_bindings(module, fn, param, value, wanted, site)
        ]
        for param, (name, dtype) in bound:
            self.check_bound(module, fn, param, name, dtype, site)
            if types.setdefault(name, dtype) != dtype:
                raise self.error(site, f"type parameter `{name}` is {types[name]} and `{param.arg}` is {dtype}")
        if unbound := wanted - types.keys() - union_only(fn):
            raise self.error(site, f"type parameter `{min(unbound)}` is unbound")
        return types

    def tensor_result(self, module: Module, fn: ast.FunctionDef, result: TensorType) -> None:
        """Check a tensor that a helper returns against its annotation: the same rank and dtype."""
        annotation = fn.returns
        assert annotation is not None
        if module.resolve(annotation, self.types) != result:
            raise self.error(
                annotation,
                f"the result of `{fn.name}` is declared {ast.unparse(annotation)}, but returns a rank {result.rank} "
                f"tensor of {result.dtype}",
            )

    def argument(self, param: ast.arg, node: ast.expr) -> Binding | None:
        """Evaluate a call argument in the caller's scope; a view of a tensor is refused for a whole tensor."""
        head = head_name(param.annotation)
        kind = None if head is None else getattr(self.module.sketch(head), "__name__", None)
        if kind not in ("Vector", "Matrix", "Tensor3", "Tensor") or not isinstance(
            node, ast.Subscript | ast.Attribute | ast.Call
        ):
            return self.binding(node)
        try:
            value = self.binding(node)
        except CaptureError as error:
            raise self.view_refusal(node) from error
        if value is not None and not isinstance(value, TensorVal):
            raise self.view_refusal(node)
        return value

    def view_refusal(self, node: ast.expr) -> CaptureError:
        if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice | ast.Tuple):
            hint = f"pass {ast.unparse(node.value)} and the row index `{ast.unparse(node.slice)}` to the helper instead"
        else:
            hint = "pass the tensor itself and apply the view inside the helper instead"
        return self.error(
            node,
            f"a view of `{ast.unparse(node)}` cannot be passed as a tensor yet (views: #layout-descriptor); {hint}",
        )

    def bind_argument(
        self, fn: ast.FunctionDef, param: ast.arg, arg: Binding | None, span: Span, pure: bool
    ) -> tuple[str, Expr] | None:
        """Bind a parameter to its argument; a tile argument that became a local is returned with its value.

        An entry int the helper never rebinds stays the entry, so a branch on it can ask the launch to key it."""
        if arg is None:
            raise self.error(param, f"parameter `{param.arg}` needs a value")
        if (declared := self.declared(fn, param.annotation)) is not None:
            return self.bind_tile(fn, param, self.check_tile_argument(param, arg, span, declared), span, pure)
        arg, either = self.union_argument(fn, param, arg, span)
        if isinstance(arg, Expr) and isinstance(arg.type, TileType) and not self.scalar_annotated(fn, param):
            return self.bind_tile(fn, param, arg, span, pure)
        stores = loop_stored(fn)
        carried = param.arg in stores
        if param.annotation is None:
            constant = (
                isinstance(arg, Const) and not carried and (arg.dtype == PY_FLOAT or not self.assigned[param.arg])
            )
            read = arg.operand if isinstance(arg, Cast) else arg
            entry = isinstance(read, Param) and not carried and not self.assigned[param.arg]
            if isinstance(arg, Expr) and not constant and not entry:
                self.assign_argument(param, arg, span, carried=carried)
            else:
                self.keep_argument(param, arg, span)
            return None
        if (given := self.misfit(param.annotation, arg)) is not None:
            declared = ast.unparse(param.annotation)
            raise self.error(
                span,
                f"parameter `{param.arg}` of `{fn.name}` is `{declared}`, and its argument is `{given}`"
                + self.conversion_remedy(param.annotation, arg),
            )
        union = len(union_members(param.annotation)) > 1 or self.module.alias_members(param.annotation) is not None
        held = union and isinstance(arg, StructVal | Seq | Packed | TensorVal)
        if held or isinstance(arg, FunctionVal | TypeVal) or annotation_head(param.annotation) in HELD_HEADS:
            self.keep_argument(param, arg, span)
            return None
        if is_generic_union(fn, param.annotation) or either:
            if isinstance(arg, Expr) and ((not isinstance(arg, Const) and self.assigned[param.arg]) or carried):
                self.assign_argument(param, arg, span, carried=carried)
            else:
                self.env[param.arg] = arg
            return None
        want = self.module.resolve(param.annotation, self.types)
        if not isinstance(want, Dtype):
            self.keep_argument(param, arg, span)
            return None
        want = U1 if want == PY_BOOL else want
        if not isinstance(arg, Expr):
            what = WHAT.get(type(arg), type(arg).__name__)
            raise self.error(
                span, f"parameter `{param.arg}` takes a {want}; expected a value, got {what}: `{param.arg}`"
            )
        if isinstance(arg.type, TileType):
            raise self.error(
                param.annotation,
                f"parameter `{param.arg}` is annotated as the scalar {want}, but receives "
                f"{arg.dtype} tile: annotate it `Tile[{want}]`, or leave it unannotated",
            )
        value = arg if self.generic(arg, want) else self.exact(arg, want, param, f"argument `{param.arg}`")
        read = value.operand if isinstance(value, Cast) else value
        entry_int = isinstance(read, Param) and read.type == PY_INT
        if (isinstance(value, Const) or entry_int) and not (carried or self.assigned[param.arg]):
            self.env[param.arg] = value
        else:
            self.assign_argument(param, value, span, carried=carried)
        return None

    def conversion_remedy(self, annotation: ast.expr, value: Binding) -> str:
        """The conversion that makes a number the one type its parameter takes, or "" where none does."""
        if not isinstance(value, Expr) or isinstance(value.type, TileType) or len(union_members(annotation)) > 1:
            return ""
        try:
            want = self.module.resolve(annotation, self.types)
        except CaptureError:
            return ""
        return f": convert it with .to(T.{want})" if isinstance(want, Dtype) and not want.is_py else ""

    def misfit(self, annotation: ast.expr, value: Binding) -> str | None:
        """The type of a value that lacks the type an annotation names, as written, or None when it has it.

        A number against a number type is left to the conversion its binding checks, and an annotation this scope cannot
        resolve to the binding."""
        if len(members := union_members(annotation)) > 1:
            reasons = [self.misfit(member, value) for member in members]
            return None if None in reasons else reasons[0]
        given = self.spelled(value)
        match head := annotation_head(annotation):
            case "tuple" | "list":
                wanted = slice_args(annotation.slice) if isinstance(annotation, ast.Subscript) else []
                if not wanted or not isinstance(value, Seq | Packed):
                    return given
                if head == "list" or (isinstance(wanted[-1], ast.Constant) and wanted[-1].value is ...):
                    wanted = wanted[:1] * len(value.items)
                fits = len(wanted) == len(value.items) and not any(map(self.misfit, wanted, value.items, strict=True))
                return None if fits else given
            case "Kernel" | "Callable":
                return None if isinstance(value, FunctionVal | OperationVal) else given
            case "type":
                return None if isinstance(value, TypeVal) else given
            case "Method":
                return None if isinstance(value, VersionVal) else given
            case "Tile":
                return None
        try:
            wants = self.module.alias_members(annotation) or [self.module.resolve(annotation, self.types)]
        except CaptureError:
            return None
        return None if any(self.typed_as(want, value) for want in wants) else given

    def typed_as(self, want: Resolved, value: Binding) -> bool:
        """Whether a value has the type an annotation resolved to; a kind this does not check counts as had."""
        match want:
            case TensorType():
                return isinstance(value, TensorVal) and value.ref.type == want
            case StructDef():
                return isinstance(value, StructVal) and derives(value.definition, want)
            case Dtype() if want == PY_BOOL:
                return isinstance(value, Expr) and value.type in (U1, PY_BOOL)
            case Dtype() if isinstance(value, Expr) and isinstance(value.type, Dtype):
                fits = value.type == want or value.type.is_py or self.generic(value, want)
                return fits or self.arith.common(value.type, want) == want
        return True

    def typed_members(self, param: ast.arg, value: Binding | None) -> Iterator[tuple[ast.arg, Binding | None]]:
        """A parameter with its argument, or each member of a `tuple[...]` or `list[...]` one with its item."""
        annotation = param.annotation
        sequence = annotation_head(annotation) in ("tuple", "list") and isinstance(annotation, ast.Subscript)
        if not sequence or not isinstance(value, Seq | Packed):
            yield param, value
            return
        wanted = [w for w in slice_args(annotation.slice) if not (isinstance(w, ast.Constant) and w.value is ...)]
        for index, item in enumerate(value.items):
            member = located(ast.arg(arg=param.arg, annotation=wanted[min(index, len(wanted) - 1)]), param)
            yield from self.typed_members(member, item)

    def keep_argument(self, param: ast.arg, value: Binding, span: Span) -> None:
        """Bind an argument as it is, and a register sequence the function binds again in locals of its own."""
        if isinstance(value, Seq) and self.assigned[param.arg]:
            self.assigned[param.arg] += 1
            self.assign_name(param.arg, value, param, span)
        else:
            self.env[param.arg] = value

    def assign_argument(self, param: ast.arg, value: Binding, span: Span, *, carried: bool) -> None:
        """Bind an argument to its parameter as a name.

        It is given twice where the function assigns it again. A constant that no loop carries on stays one."""
        if self.assigned[param.arg] and (carried or not isinstance(value, Const)):
            self.assigned[param.arg] += 1
        self.assign_name(param.arg, value, param, span)

    def number_union(self, annotation: ast.expr | None) -> frozenset[Dtype]:
        """The number types of an annotation that is a union of them, such as `f16 | bf16`, else none."""
        members = union_members(annotation) if annotation is not None else []
        sketches = [self.module.sketch(member) for member in members]
        if len(members) < 2 or not all(is_sketch_type(sketch) for sketch in sketches):
            return frozenset()
        return frozenset(from_sketch(sketch) for sketch in sketches if is_sketch_type(sketch))

    def admitted_argument(
        self, fn: ast.FunctionDef, param: ast.arg, arg: Expr, admitted: frozenset[Dtype], span: Span
    ) -> Expr:
        """The argument of a parameter annotated with a union of number types, which brings one of them."""
        have = arg.dtype
        if have not in admitted:
            wanted = " | ".join(sorted(map(str, admitted)))
            raise self.error(span, f"`{fn.name}` takes {param.arg}: {wanted}, and the argument is {have}")
        return arg

    def union_argument(self, fn: ast.FunctionDef, param: ast.arg, arg: Binding, span: Span) -> tuple[Binding, bool]:
        """An argument checked against `u32 | Tile[u32]`, and whether the parameter is such a union."""
        if admitted := self.number_union(param.annotation):
            return self.admitted_argument(fn, param, self.union_value(param, arg, span), admitted, span), True
        element = self.container_union(self.module, param.annotation)
        if param.annotation is None or element is None or not isinstance(arg, Expr):
            return arg, element is not None
        have = arg.dtype
        if have.is_py:
            return self.coerce(arg, element, param), True
        if not any(self.names_number(self.module, member, have) for member in union_members(param.annotation)):
            raise self.error(
                span,
                f"`{fn.name}` takes {param.arg}: {ast.unparse(param.annotation)}, and the argument is {have}. Instead: "
                f"convert it with .to(T.{element})",
            )
        return arg, True

    def union_value(self, param: ast.arg, arg: Binding, span: Span) -> Expr:
        """The value that a number union such as `u32 | u64` takes; anything else is refused by name."""
        if isinstance(arg, Expr):
            return arg
        what = WHAT.get(type(arg), type(arg).__name__)
        union = "a number" if param.annotation is None else ast.unparse(param.annotation)
        raise self.error(span, f"parameter `{param.arg}` takes {union}; expected a value, got {what}: `{param.arg}`")

    def member_element(self, module: Module, member: ast.expr) -> Dtype | None:
        """The element type a member of a union names."""
        if (name := element_name(member)) in self.types:
            return self.types[name]
        element = member.slice if isinstance(member, ast.Subscript) else member
        return self.declared_dtype(module, element.elts[0] if isinstance(element, ast.Tuple) else element)

    def generic_tile(self, module: Module, fn: ast.FunctionDef, result: Expr) -> bool:
        """Whether a tile result of a function with type parameters keeps its own type."""
        if not isinstance(result.type, TileType) or fn.returns is None or not (generic := generic_names(fn)):
            return False
        return element_name(fn.returns) in generic or module.dtype(fn.returns, self.types) == result.type.dtype

    def declared(self, fn: ast.FunctionDef, annotation: ast.expr | None) -> DeclaredTile | None:
        """The tile a parameter or result annotation of `fn` declares, or None when it names no tile."""
        if annotation is None:
            return None
        return tile_annotation(self.module, annotation, self.types, generic_names(fn))

    def check_tile_argument(self, param: ast.arg, arg: Binding | None, span: Span, declared: DeclaredTile) -> Expr:
        """The tile argument of a parameter that declares a tile, refused where it does not fit."""
        if not (isinstance(arg, Expr) and isinstance(arg.type, TileType)):
            raise self.error(
                span, f"parameter `{param.arg}` is declared a tile, but receives a value that is not a tile"
            )
        if reason := declared.refusal(arg.type):
            raise self.error(span, f"parameter `{param.arg}` {reason}")
        return arg

    def check_tile_result(
        self, fn: ast.FunctionDef, node: ast.expr, declared: DeclaredTile, result: Binding | None
    ) -> None:
        """The result of a block declared as a tile must be a tile of the declared dtype and shape."""
        if not (isinstance(result, Expr) and isinstance(result.type, TileType)):
            raise self.error(node, f"the result of `{fn.name}` is declared a tile, but is not one")
        if reason := declared.refusal(result.type):
            raise self.error(node, f"the result of `{fn.name}` {reason}")

    def check_block(
        self,
        module: Module,
        fn: ast.FunctionDef,
        bound: Sequence[tuple[ast.arg, Binding | None, Span]],
        site: Span,
        enclosing: Mapping[str, Binding] | None,
    ) -> None:
        """Refuse a buffer bound both to a parameter that the block writes and to another it reads or writes."""
        buffers = {param.arg: arg.ref.path for param, arg, _ in bound if isinstance(arg, TensorVal)}
        if not self.guards and len(buffers) < 2:
            return
        effects = effects_of(FunctionVal(module, fn, enclosing))
        if self.guards and effects.synchronizes and not is_library(module) and not self.frames:
            self.join(fn.name, effects.group, site)
        if refusal := alias_refusal(fn.name, effects, buffers):
            name, message = refusal
            raise self.error(next(span for param, _, span in bound if param.arg == name), message)

    def may_write(self, module: Module, fn: ast.FunctionDef, seen: frozenset[ast.FunctionDef] = frozenset()) -> bool:
        """Whether a helper's body can write memory, by a store, a barrier, a raise or a call that can."""
        writes, names, called = _doing(fn)
        return (
            writes
            or any(isinstance(self.env.get(name), StructVal) for name in called)
            or any(self.writes_when_called(module, name, seen) for name in names)
        )

    def writes_when_called(self, module: Module, name: str, seen: frozenset[ast.FunctionDef]) -> bool:
        """Whether a call of `name` can write: a function value, or a function of the program that writes."""
        if isinstance(self.env.get(name), FunctionVal):
            return True
        found = module.lookup(name)
        return (
            found is not None
            and isinstance(found[1], ast.FunctionDef)
            and found[1] not in seen
            and self.may_write(found[0], found[1], seen | {found[1]})
        )

    def union_result(self, module: Module, fn: ast.FunctionDef, returns: ast.expr, result: Expr | TensorVal) -> None:
        """The result of a function that returns a union: the member that its arguments matched."""
        if isinstance(result, Expr) and result.dtype.is_py:
            return
        tile = isinstance(result, Expr) and isinstance(result.type, TileType)
        dtype = result.ref.type.dtype if isinstance(result, TensorVal) else result.dtype
        expected = Tile if tile else Tensor if isinstance(result, TensorVal) else None
        shaped = [
            (member, named)
            for member in union_members(returns)
            if (module.sketch(member.value) if isinstance(member, ast.Subscript) else None) is expected
            and (named := self.member_element(module, member)) is not None
        ]
        if not shaped:
            raise self.error(
                returns, f"the result of `{fn.name}` is {dtype}, which its return annotation does not name"
            )
        if all(dtype != named for _, named in shaped):
            member, named = shaped[0]
            name = element_name(member)
            bound = f"`{name}` is bound to {named}" if name in self.types else f"its return annotation names {named}"
            raise self.error(returns, f"the result of `{fn.name}` is {dtype}, but {bound}")

    def check_returns(self, fn: ast.FunctionDef) -> None:
        """A function returns once, as its last statement; a `return` in a loop or a branch is refused."""
        for item in own_returns(fn):
            if item is not fn.body[-1]:
                raise self.error(
                    item,
                    "`return` must be the last statement; "
                    "assign the result in each branch and return it once at the end",
                )

    def check_none_returns(self, fn: ast.FunctionDef) -> None:
        """Refuse a `return <value>` in a kernel annotated `-> None`, which writes its outputs."""
        if not names_none(fn.returns):
            return
        for item in own_returns(fn):
            if item.value is not None and not names_none(item.value):
                raise self.error(
                    item,
                    f"`{fn.name}` is annotated `-> None`, so it returns nothing, but this `return` returns a value: "
                    "drop the annotation to return the array, or write the result into an argument and end with a bare "
                    "`return`",
                )
