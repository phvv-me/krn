import ast
import copy
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import Placeholder, lru_cache
from types import FunctionType

from ..._internals import operation_source
from ..._internals.operation import Key as OperationKey
from ...constants import SYNTAX
from ...errors import CaptureError, Span, TargetError
from ...frontend.memory import Space
from .. import branch_returns
from ..binding import BindingError, Source, assign, default_values, own_nodes, parameters, unsupported_call, walked
from ..dtypes import PY_BOOL, PY_FLOAT, PY_INT, U1, Dtype
from ..exceptions import NeedsConstant
from ..ir import Access, Capture, Const, Expr, TensorRef, TensorType, Var, WholeWarps, substitute_statements
from ..source import KERNEL_DECORATORS, FuncOrClass, Module, Role, decorators, foldable
from ..syntax import located, name_read
from .arguments import Arguments, stored_in, without_none
from .instructions import COLLECTIVE_FILE
from .operators import head_name, union_members
from .sequences import yielded_in
from .values import (
    Absent,
    Auto,
    Binding,
    BoundArgument,
    BoundScalar,
    BoundTensor,
    Callee,
    Consumer,
    FunctionVal,
    Lowered,
    Reach,
    SequenceScope,
    StructVal,
    TensorVal,
    TypeVal,
    lambda_definition,
)

COMPTIME_BUILTINS = {"range": range, "len": len, "min": min, "max": max, "abs": abs, "int": int}


def _called_from(error: CaptureError, context: str) -> CaptureError:
    """An error in an expanded function, with the call that expanded it."""
    match error:
        case TargetError():
            return TargetError(error.feature, error.target, error.reason + context, error.instead, span=error.span)
        case NeedsConstant():
            return NeedsConstant(CaptureError(error.span, error.message + context), error.entries)
    return CaptureError(error.span, error.message + context)


def assigned_names(fn: ast.FunctionDef) -> Counter[str]:
    """How often `fn` assigns each name in its own scope, not in a comprehension or a local function."""
    return Counter(_assigned(fn))


@lru_cache(maxsize=SYNTAX)
def _assigned(fn: ast.FunctionDef) -> tuple[str, ...]:
    return tuple(name.id for name in stored_in([*own_nodes(fn)]))


@lru_cache(maxsize=SYNTAX)
def _reaches(fn: ast.FunctionDef) -> tuple[Reach, ...]:
    """Each different use of a name in `fn`, in the order of the first."""
    nodes = walked(fn)
    loads = {id(n.value) for n in nodes if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load)}
    loads |= {id(n.value) for n in nodes if isinstance(n, ast.Attribute) and n.attr == "shape"}
    owners = {id(n.value) for n in nodes if isinstance(n, ast.Attribute)}
    found: dict[Reach, None] = {}
    for item in nodes:
        access = Access.READ if id(item) in loads else Access.READ_WRITE
        match item:
            case ast.Name(id=name, ctx=ast.Load()):
                found[Reach(name, None, access, id(item) not in owners)] = None
            case ast.Attribute(value=ast.Name(id=name), attr=field):
                found[Reach(name, field, access, False)] = None
    return tuple(found)


class Inlining(Arguments):
    """The calls that a kernel expands where they stand: helpers, partials and the bodies of operations."""

    def bind_callee(self, arg: ast.arg, callee: Callee) -> None:
        """Bind a kernel argument to its function, which a call of the parameter expands as a helper.

        Its partial's numbers are literals of the body, and its tensors are operands that the launch passes after the
        parameters."""
        head = head_name(arg.annotation)
        if head is not None and getattr(self.module.sketch(head), "__name__", None) != "Kernel":
            raise self.error(
                arg,
                f"parameter `{arg.arg}` receives a kernel, so its annotation names one, as "
                f"`{arg.arg}: Kernel[[T.f32], T.f32]`, or is left out",
            )
        self.env[arg.arg] = self.bound_function(callee, self.module.span(arg))

    def bound_function(self, callee: Callee, span: Span) -> FunctionVal:
        """Inline a callback with its recursively bound arguments."""
        module = Module.read(callee.path)
        args = tuple(None if bound is None else self.bound(bound, span) for bound in callee.args)
        keywords = tuple((key, self.bound(bound, span)) for key, bound in callee.keywords)
        if callee.source is None:
            definition = module.kernel(callee.name)
        else:
            source = callee.source
            node = source.find(module)
            definition = lambda_definition(node) if isinstance(node, ast.Lambda) else node
            if source.captures or source.positional or source.keywords or node.args.defaults or node.args.kw_defaults:
                definition = copy.copy(definition)
                definition.args = source.arguments(node)
        return FunctionVal(module, definition, args=args, keywords=keywords, binding_path=callee.param)

    def bound(self, bound: BoundArgument, span: Span) -> Binding:
        """Lower a callback, a constant or a runtime tensor operand."""
        match bound:
            case Callee():
                return self.bound_function(bound, span)
            case BoundScalar(value=number, dtype=dtype):
                return Const(dtype, number, span=span)
            case BoundTensor(name=name):
                tensor = TensorType(self.dtypes[name], self.ranks[name])
                self.operands.append((name, tensor))
                return TensorVal(TensorRef((name,), tensor))

    def call_callable(self, callee: FunctionVal, node: ast.Call) -> Binding | None:
        """A call of a kernel argument, with the values its partial bound joined by Python's rules.

        A placeholder takes the next positional argument, the rest follow, and a keyword of the call overrides the
        partial's."""
        if not callee.args and not callee.keywords:
            return self.inline(callee.module, callee.definition, node, None, enclosing=callee.enclosing)
        if reason := unsupported_call(node):
            raise self.error(node, reason)
        names: dict[str, Binding] = {}
        given = iter(node.args)
        args: list[ast.expr] = []
        for index, bound in enumerate(callee.args):
            if bound is None:
                if (supplied := next(given, None)) is None:
                    raise self.error(
                        node,
                        f"`{callee.definition.name}` leaves positional argument {index + 1} to the partial's "
                        "placeholder, and this call gives none",
                    )
                args.append(supplied)
            else:
                args.append(self.bound_name(f"<bound {index}>", bound, names, node))
        args.extend(given)
        keywords: dict[str | None, ast.expr] = {
            key: self.bound_name(f"<bound {key}>", bound, names, node) for key, bound in callee.keywords
        }
        keywords |= {keyword.arg: keyword.value for keyword in node.keywords}
        call = located(ast.Call(node.func, args, [ast.keyword(arg=k, value=v) for k, v in keywords.items()]), node)
        with self.bindings(names):
            return self.inline(callee.module, callee.definition, call, None, enclosing=callee.enclosing)

    def bound_name(self, name: str, bound: Binding, names: dict[str, Binding], node: ast.Call) -> ast.Name:
        """A name for a value a partial bound, which the call reads from the scope `names` binds it in."""
        names[name] = bound
        return located(name_read(name), node)

    def undecorated(self, found: tuple[Module, FuncOrClass], node: ast.Call) -> tuple[Module, FuncOrClass]:
        """The definition that a name binds; one that another decorator replaces is refused by name."""
        wrapping = [d for d in decorators(found[1]) if d not in KERNEL_DECORATORS | {"struct", "on"}]
        if wrapping:
            names = ", ".join(wrapping)
            message = (
                f"`{found[1].name}` is decorated with {names}, which krn does not expand: decorate it with @kernel"
            )
            raise self.error(node, message)
        return found

    def expand_operation(self, function: FunctionType, node: ast.Call) -> Binding | None:
        """Expand a registered body at the call site, with the caller's span and its arguments bound."""
        module, definition = self.definition_of_function(function)
        if definition.args.vararg is not None and len(node.args) != len(definition.args.args):
            if len(node.args) == 1:
                return self.fold(node, function.__name__)
            return self.expr(self.left_fold(node))
        pushed: list[tuple[FunctionType, OperationKey]] = []
        narrowed: list[Dtype] = []
        if definition.args.vararg is not None:
            definition = copy.copy(definition)
            definition.args = copy.copy(definition.args)
            definition.args.vararg = None

        try:
            result = self.inline(
                module,
                definition,
                node,
                None,
                lower=lambda args: self.narrow_call(function, args, node, pushed, narrowed),
            )
        finally:
            for _ in pushed:
                self.operations.pop()
                self.versions.pop()
        back = self.back_type(narrowed, result)
        if back is None or not isinstance(result, Expr):
            return self.as_fraction(node, result)
        return self.narrowed_back(function, back, result, node)

    def enter_body(
        self, function: FunctionType, key: OperationKey, version: str, pushed: list[tuple[FunctionType, OperationKey]]
    ) -> None:
        """Note that the body of a call is being expanded, in the version that the calls it makes inherit."""
        self.operations.append((function, key))
        self.versions.append(version)
        pushed.append((function, key))

    def call_function(self, found: tuple[Module, FuncOrClass], node: ast.Call) -> Binding | None:
        module, fn = found
        if isinstance(fn, ast.ClassDef):
            return self.construct(module, fn, node)
        if isinstance(fn, ast.AsyncFunctionDef):
            raise self.error(node, f"`{fn.name}` is async, and async functions are not lowered in this slice")
        constants = not node.keywords and len(node.args) == len(fn.args.args)
        if foldable(fn) and constants and all(self.known_constant(a) for a in node.args):
            self.roles[fn.name] |= {Role.CALLEE, Role.FOLDED}
            return self.folded(module, fn, node)
        return self.inline(module, fn, node, None)

    def construct(self, module: Module, cls: ast.ClassDef, node: ast.Call) -> StructVal:
        """A struct built in the kernel, each field from the call or from its default."""
        if "struct" not in decorators(cls):
            raise self.error(node, f"`{cls.name}` is not a @struct")
        definition = module.struct(cls)
        if definition.type_params:
            raise self.error(node, f"construct generic struct {cls.name} on the host")
        given = self.arguments(node, (), tuple(field.name for field in definition.fields))
        values: dict[str, Binding] = {}
        for field in definition.fields:
            if field.name in given:
                value = self.binding(given[field.name])
            elif field.default is None:
                raise self.error(node, f"`{cls.name}` is missing {field.name}")
            else:
                saved, self.module = self.module, module
                try:
                    value = self.binding(field.default)
                finally:
                    self.module = saved
            if value is None:
                raise self.error(node, f"field `{field.name}` needs a value")
            if definition.folds(field) and not isinstance(value, Const | TypeVal | Auto):
                raise self.capture_constant(node, f"field `{field.name}`")
            if not definition.folds(field) and isinstance(value, Expr):
                dtype = module.resolve(field.annotation, self.types)
                if isinstance(dtype, Dtype) and dtype not in (PY_INT, PY_FLOAT):
                    value = self.exact(value, dtype, node, f"field `{field.name}`")
            if isinstance(value, Expr) and not isinstance(value, Const | Var):
                value = self.expr(self.hold(value, node, field.name))
            values[field.name] = self.settled(value, self.module.span(node))
        return StructVal(definition, values, {})

    def call_partial(self, node: ast.Call) -> FunctionVal:
        """`partial(f, ...)` in a body: the @kernel function `f` with the values and `Placeholder`s it binds."""
        if reason := unsupported_call(node):
            raise self.error(node, reason)
        target = self.binding(node.args[0]) if node.args else None
        if not isinstance(target, FunctionVal) or target.args or target.keywords:
            raise self.error(
                node,
                f"`{ast.unparse(node)}` is not a partial of one @kernel function, the only form a body expands. "
                "Instead: write a @kernel function that makes the call and pass that",
            )
        args = tuple(
            None if operation_source.named_object(self.module, arg) is Placeholder else self.element(arg)
            for arg in node.args[1:]
        )
        keywords = tuple((keyword.arg, self.element(keyword.value)) for keyword in node.keywords if keyword.arg)
        return replace(target, args=args, keywords=keywords)

    def folded(self, module: Module, fn: ast.FunctionDef, node: ast.Call) -> Const:
        """Evaluate a foldable function, one `return <expression>` over `int`s and `bool`s, on constants."""
        (expression,) = (s.value for s in fn.body if isinstance(s, ast.Return) and s.value is not None)
        args = [self.const_value(a, f"an argument of the folded `{fn.name}`") for a in node.args]
        scope = dict(zip((a.arg for a in fn.args.args), args, strict=True))
        value = eval(
            compile(ast.Expression(expression), module.file, "eval"), {"__builtins__": COMPTIME_BUILTINS}, scope
        )
        return Const(U1 if isinstance(value, bool) else PY_INT, value, span=self.module.span(node))

    def inline(
        self,
        module: Module,
        fn: ast.FunctionDef,
        node: ast.Call,
        owner: StructVal | None,
        consumer: Consumer | None = None,
        enclosing: Mapping[str, Binding] | None = None,
        lower: Callable[[list[Binding | None]], Lowered] | None = None,
    ) -> Binding | None:
        """Bind the arguments of a call by Python's rules, in the order written, and expand the function."""
        if reason := unsupported_call(node):
            raise self.error(node, reason)
        skip = 1 if owner else 0
        keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
        try:
            sources = assign(
                fn, callee=ast.unparse(node.func), positional=len(node.args), keywords=list(keywords), skip=skip
            )
        except BindingError as error:
            raise self.error(node, str(error)) from error
        by_source = {
            source: param for param, source in zip(parameters(fn)[skip:], sources, strict=True) if source is not None
        }
        given: dict[Source, Binding | None] = {}
        spans: dict[Source, Span] = {}
        for source, value in [*enumerate(node.args), *keywords.items()]:
            omitted = lower is not None and isinstance(value, ast.Constant) and value.value is None
            given[source] = None if omitted else self.argument(by_source[source], value)
            spans[source] = self.module.span(value)
        site = self.module.span(node)
        args = [None if source is None else given[source] for source in sources]
        if lower is None:
            args = self.adopted_literals(module, fn, args, skip, node)
            if owner is None and (chosen := self.routed_definition(module, node, fn, args)) is not None:
                module, fn = chosen
        if lower is not None:
            lowered = lower(args)
            if not isinstance(lowered, tuple):
                return lowered
            module, fn, args = lowered
        arg_spans = [site if source is None else spans[source] for source in sources]
        return self.expand(module, fn, args, arg_spans, site, owner=owner, consumer=consumer, enclosing=enclosing)

    def expand(
        self,
        module: Module,
        fn: ast.FunctionDef,
        args: Sequence[Binding | None],
        spans: Sequence[Span],
        site: Span,
        *,
        owner: StructVal | None = None,
        consumer: Consumer | None = None,
        enclosing: Mapping[str, Binding] | None = None,
    ) -> Binding | None:
        """Expand a function or a struct method with its arguments bound to parameters, as locals or aliases."""
        written, fn = fn, branch_returns.single(module.set_typed(fn))
        if written in self.bodies:
            self.bodies.add(fn)
        callbacks = tuple(v.binding_path for v in args if isinstance(v, FunctionVal) and v.binding_path)
        expansion = (fn, owner.definition.name if owner is not None else None, callbacks)
        if expansion in self.expanding:
            raise self.error(
                site, f"`{fn.name}` calls itself: recursion is not supported, since a helper is expanded at each call"
            )
        folds = owner is not None and owner.definition.name == "ThreadBlock" and fn.name == "reduce"
        if folds and module.path.resolve() == COLLECTIVE_FILE:
            self.whole_warps = WholeWarps(self.target.arch, self.target.warp_size)
        skip = 1 if owner else 0
        signature, defaults = parameters(fn)[skip:], default_values(fn)[skip:]
        params = [without_none(param) for param in signature]
        types = self.expanded_types(module, fn, list(zip(params, args, strict=True)), owner, site)
        generator = yielded_in(fn)
        if generator and consumer is None:
            raise self.error(
                site, f"`{fn.name}` has `yield`: iterate it with `for ... in {fn.name}(...)` or `sum(...)`"
            )
        assigned = assigned_names(fn)
        self.check_block(module, fn, list(zip(params, args, spans, strict=True)), site, enclosing)
        saved = (self.env, self.module, self.returned, self.consumer, self.types, self.assigned, self.maybe_unbound)
        caller, caller_weak, caller_sequences = self.function, self.weak, self.sequences
        inherited = {name: value for name, value in (enclosing or {}).items() if name not in assigned}
        scope: dict[str, Binding] = {**inherited, **({"self": owner} if owner else {})}
        self.env, self.module, self.returned, self.sequences = scope, module, None, SequenceScope()
        self.weak = {name: weak for name, weak in caller_weak.items() if name in inherited}
        outer = inherited.keys() - {param.arg for param in params}
        self.maybe_unbound = {name: kind for name, kind in self.maybe_unbound.items() if name in outer}
        self.types, self.assigned, self.function = types, assigned, fn
        self.consumer = consumer if generator else self.consumer
        self.call_sites.append(site)
        self.frames.append(fn)
        self.expanding.append(expansion)
        try:
            self.record_captures(fn, enclosing, owner, assigned)
            pure = not self.may_write(module, fn) and not any(isinstance(arg, FunctionVal | StructVal) for arg in args)
            pending: list[tuple[str, Expr]] = []
            for optional, param, default, arg, span in zip(signature, params, defaults, args, spans, strict=True):
                if arg is None and default is not None:
                    arg = self.binding(default)
                if generator and arg is not None:
                    arg = self.settled(arg, span)
                if isinstance(arg, Absent):
                    self.bind_absent(fn, optional, span)
                elif local := self.bind_argument(fn, param, arg, span, pure):
                    pending.append(local)
            self.classify(fn, Role.CALLEE, scope.get(params[0].arg) if params else None, owner)
            self.check_returns(fn)
            start = len(self.out)
            for statement in fn.body:
                self.stmt(statement)
            for name, value in pending:
                self.out[start:] = substitute_statements(self.out[start:], name, value)
            result = self.returned
            self.untyped(fn, params, defaults, args, result)
            result = self.returned_value(module, fn, result)
            for name, value in pending:
                result = self.local_result(name, value, result)
        except CaptureError as error:
            raise _called_from(error, f", called from {site}" if module.file != saved[1].file else "") from None
        finally:
            self.call_sites.pop()
            self.frames.pop()
            self.expanding.pop()
            self.env, self.module, self.returned, self.consumer, self.types, self.assigned, self.maybe_unbound = saved
            self.function, self.weak, self.sequences = caller, caller_weak, caller_sequences
        return result

    def returned_value(self, module: Module, fn: ast.FunctionDef, result: Binding | None) -> Binding | None:
        """The result of an expanded function, checked against the type that it names and converted to it."""
        if (returns := fn.returns) is None:
            return result
        single = len(union_members(returns)) == 1
        if (declared := self.declared(fn, returns)) is not None:
            self.check_tile_result(fn, returns, declared, result)
        elif single and isinstance(result, Expr) and not self.generic_tile(module, fn, result):
            dtype = module.dtype(returns, self.types)
            if dtype == PY_BOOL and not result.dtype.is_py:
                dtype = U1
            if dtype not in (PY_INT, PY_FLOAT):
                return self.exact(result, dtype, returns, f"the result of `{fn.name}`")
        elif single and isinstance(result, TensorVal):
            self.tensor_result(module, fn, result.ref.type)
        elif not single and isinstance(result, Expr | TensorVal):
            self.union_result(module, fn, returns, result)
        elif result is not None and (given := self.misfit(returns, result)):
            raise self.error(returns, f"`{fn.name}` returns `{ast.unparse(returns)}`, and its result is `{given}`")
        return result

    def record_captures(
        self,
        fn: ast.FunctionDef,
        enclosing: Mapping[str, Binding] | None,
        owner: StructVal | None,
        assigned: Counter[str],
    ) -> None:
        """Record the global tensors `fn` reaches without an argument, by name, field or whole struct."""
        skip = 1 if owner else 0
        shadowed = {arg.arg for arg in parameters(fn)[skip:]} | set(assigned)
        scope = {**(enclosing or {}), **({"self": owner} if owner else {})}
        held = {n: v for n, v in scope.items() if isinstance(v, StructVal | TensorVal) and n not in shadowed}
        for use in _reaches(fn) if held else ():
            match held.get(use.name):
                case TensorVal(ref=ref) if use.field is None:
                    self.record_capture(ref, use.access)
                case StructVal(fields=fields) if use.field is not None:
                    if isinstance(field := fields.get(use.field), TensorVal):
                        self.record_capture(field.ref, use.access)
                case StructVal(fields=fields) if use.whole:
                    for field in fields.values():
                        if isinstance(field, TensorVal):
                            self.record_capture(field.ref, Access.READ_WRITE)

    def record_capture(self, ref: TensorRef, access: Access) -> None:
        """Record a global tensor that a callable reaches; a read-write use of it replaces a read-only one."""
        if ref.space is not Space.GLOBAL:
            return
        held = self.captures.get(ref.path)
        if held is None or access is Access.READ_WRITE:
            self.captures[ref.path] = Capture(ref.path, ref.type, access)

    def body_without_row(self, node: ast.Call, declaration: str) -> CaptureError:
        """The refusal of a declared body: on a target with no row, or in a call that a kernel itself makes."""
        if not self.operations:
            return self.error(node, f"`{declaration}(...)` is the body of an operation: a kernel cannot call it")
        return self.native_only(node)

    def native_only(self, node: ast.AST) -> CaptureError:
        """The refusal of a declared body reached on a target with no row."""
        key = self.operations[-1][1]
        called, missing = self.operations[0][1].table, key.table
        numbers = [dtype for index, dtype in enumerate(key.operands) if index not in key.selectors]
        if numbers and all(dtype.is_py for dtype in numbers):
            reached = "is called" if missing is called else f"reaches {missing.name}"
            message = (
                f"`{called.name}` {reached} with Python numbers only, and a Python number has no type until a typed "
                "operand stands beside it. Instead: give one a type, as in T.f32(2.5)"
            )
            return self.error(node, message)
        refusal = missing.refuse_without_row(self.target)
        reason = refusal.reason if missing is called else f"{refusal.reason}, which {called.name} needs"
        return self.lacking(called.name, reason, refusal.instead, node)
