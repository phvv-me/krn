import ast
import builtins
import copy
import os
from collections.abc import Sequence
from functools import partial
from types import FunctionType
from typing import NoReturn, get_origin

from ..._internals import operation, operation_source
from ...errors import CaptureError, Span, UnknownName
from ...facts import catalog
from ...types.numbers.floating import cfp
from ...types.numbers.rational import frac
from ..constants import COMPOSED
from ..dtypes import F32, F64, PY_INT, Dtype, Kind, Sketch
from ..exceptions import NeedsConstant
from ..ir import Breakpoint, Const, Expr, Op, Print, SliceType, Step, TileType, Unary
from ..returns import ALLOCATIONS, RETURNED_ALLOCATION
from ..syntax import all_of, located
from ..whole.spreads import spread
from .inlining import Inlining
from .instructions import COMPOSED_COLLECTIVES
from .names import CELLS, COMPLEX_PARTS, INTRINSICS, dotted
from .values import Binding, FunctionVal, StructVal, TensorVal, TypeVal

WHOLE_REDUCTIONS = frozenset({"sum", "prod", "mean", "max", "min"})


VENDORS = {"krn.lang.apple": "apple", "krn.lang.apple.cooperative": "apple", "krn.lang.nv.instructions": "nv"}


def python_callable_refusal[C](callee: C, written: str) -> str | None:
    """Why krn does not expand a Python callable that is no @kernel, with its way out, or None."""
    if isinstance(callee, FunctionType) and callee.__name__ == "<lambda>":
        return f"`{written}` is a lambda, which krn does not expand: write it as a def decorated with @kernel"
    if isinstance(callee, partial):
        return (
            f"`{written}` is a functools.partial, which krn does not expand: "
            "write a @kernel function that makes the call"
        )
    if isinstance(callee, FunctionType) and callee.__module__.partition(".")[0] == "krn":
        return f"`{written}` is a host function: call it before the launch and pass its result as an argument"
    return None


class Calls(Inlining):
    """Which of the kinds of call a call in a kernel is."""

    def where_call(self, function: FunctionType, node: ast.Call) -> Binding | None:
        """`where(c, x, y)` with each arm captured under its side of `c`, as the arms of a conditional are."""
        args = self.arguments(node, ("condition", "x", "y"))
        condition = self.mask(args["condition"])
        span = self.module.span(node)
        then, then_body = self.arm(condition, args["x"], node)
        orelse, else_body = self.arm(Unary(condition.type, Op.NOT, condition, span=span), args["y"], node)
        if not then_body and not else_body:
            return self.expand_operation(function, self.held_call(node, condition, then, orelse))
        if any(isinstance(e.type, TileType) for e in (condition, then, orelse)):
            self.out.extend((*then_body, *else_body))
            return self.expand_operation(function, self.held_call(node, condition, then, orelse))
        self.refuse_joined_arms(then, orelse, then_body, else_body, node)
        return self.branch_value(condition, then, then_body, orelse, else_body, node)

    def poly_call(self, node: ast.Call) -> Expr:
        """`poly(x, (c0, c1, ..., cn))` is c0 + c1 x + ... + cn x**n by Horner's rule."""
        x, coefficients = self.series_operands("poly", node)
        fused = self.expr(x).dtype in (F32, F64)
        total = coefficients[-1]
        for coefficient in reversed(coefficients[:-1]):
            step = ast.BinOp(ast.BinOp(total, ast.Mult(), x), ast.Add(), coefficient)
            total = self.fused_step(x, total, coefficient, node) if fused else step
        return self.expr(located(total, node))

    def fused_step(self, x: ast.Name, total: ast.expr, coefficient: ast.expr, node: ast.Call) -> ast.Name:
        """One step of Horner's rule, `fma(x, total, coefficient)`, computed and read back through a name."""
        fma = operation_source.named_function("krn.math.fma")
        call = located(ast.Call(node.func, [x, total, coefficient], []), node)
        return self.held_operand(self.require_expr(self.call_operation(fma, call), node), node)

    def cheb_call(self, node: ast.Call) -> Expr:
        """`cheb(x, (c0, c1, ..., cn))`, the series c0 T0(x) + ... + cn Tn(x), by Clenshaw's recurrence.

        b(k) = c(k) + 2 x b(k+1) - b(k+2) runs from b(n+1) = b(n+2) = 0 down to c0 + x b(1) - b(2)."""
        x, coefficients = self.series_operands("cheb", node)
        first = second = self.series_term(ast.BinOp(x, ast.Mult(), ast.Constant(0.0)), node)
        for coefficient in reversed(coefficients[1:]):
            twice = ast.BinOp(ast.BinOp(ast.Constant(2.0), ast.Mult(), x), ast.Mult(), first)
            step = ast.BinOp(ast.BinOp(coefficient, ast.Add(), twice), ast.Sub(), second)
            first, second = self.series_term(step, node), first
        last = ast.BinOp(ast.BinOp(coefficients[0], ast.Add(), ast.BinOp(x, ast.Mult(), first)), ast.Sub(), second)
        return self.expr(located(last, node))

    def series_operands(self, name: str, node: ast.Call) -> tuple[ast.Name, list[ast.expr]]:
        """The value of a `poly` or `cheb` call, held under a name, and its coefficients, the constant first."""
        args = self.arguments(node, ("x", "c"))
        written = self.named_series(args["c"])
        match written:
            case ast.Tuple(elts=[_, _, *_] as coefficients) if not any(
                isinstance(c, ast.Starred) for c in coefficients
            ):
                return self.series_term(args["x"], node), coefficients
        raise self.error(
            args["c"],
            f"`{name}` takes its coefficients as a tuple of 2 or more written at the call or named by a module "
            f"constant, the constant term first: `{name}(x, (c0, c1, c2))`",
        )

    def named_series(self, written: ast.expr) -> ast.expr:
        """The tuple a name stands for where coefficients are named, else the expression as written."""
        if isinstance(written, ast.Name) and written.id in self.module.constants:
            return copy.deepcopy(self.module.constants[written.id])
        found = self.module.sketch(written) if isinstance(written, ast.Name | ast.Attribute) else None
        if isinstance(found, Sequence) and found and all(isinstance(part, int | float) for part in found):
            parts: list[ast.expr] = [ast.Constant(part) for part in found]
            return located(ast.Tuple(parts, ast.Load()), written)
        return written

    def series_term(self, written: ast.expr, node: ast.Call) -> ast.Name:
        """The value of an expression of a series, computed once and read back through a name."""
        return self.held_operand(self.temporary(self.expr(located(written, node))), node)

    def visit_Call(self, node: ast.Call) -> Binding | None:
        if (scaled := self.scaled_constant(node)) is not None:
            return scaled
        func = node.func
        if operation.any_registered() and (function := self.registered_operation(func)) is not None:
            return self.call_operation(function, node)
        match func:
            case ast.Name(id=name) if name in self.fold_types:
                return self.fold_term(node.args[0], self.fold_types[name])
            case ast.Name(id=name) if isinstance(value := self.env.get(name), FunctionVal):
                return self.call_callable(value, node)
        if (dtype := self.called_type(func)) is not None:
            given = self.arguments(node, ("value",))["value"]
            return self.written_convert(dtype, self.expr(given), node, given, func)
        match func:
            case ast.Subscript(value=ast.Attribute(value=value, attr="pad")) if isinstance(
                base := self.binding(value), Expr
            ):
                return self.pad_step(base, func, node)
        if self.user_function(node):
            return self.user_call(node)
        path = dotted(func)
        return self.call_method(node) if (path or "").split(".")[0] in self.env else self.call_path(path, node)

    def call_path(self, path: str | None, node: ast.Call) -> Binding | None:
        """A call of a function of the program or of krn by its dotted `path`, else of a method of a value."""
        func = node.func
        if path in {f"{s}.{f}" for s, f in CELLS}:
            raise self.error(node, f"`{path}()` needs an axis; write `{path}().x`, `.y` or `.z`")
        if path == "warp.size":
            self.arguments(node, ())
            return Const(PY_INT, self.target.warp_size, span=self.module.span(node))
        if path in COMPOSED_COLLECTIVES:
            return self.composed_collective(path, node)
        if path in INTRINSICS:
            return self.intrinsic(path, node.args, node, node.keywords)
        if path in catalog.FUNCTIONS:
            return self.family(catalog.FUNCTIONS[path], node)
        if path == "block.tile":
            return self.block_tile(node)
        if path and path.startswith("atomic."):
            return self.atomic(path.removeprefix("atomic."), node)
        if path in ALLOCATIONS:
            raise self.error(node, RETURNED_ALLOCATION)
        if isinstance(func, ast.Name) and (found := self.module.lookup(func.id)):
            return self.call_function(self.undecorated(found, node), node)
        callee = self.module.sketch(func)
        if isinstance(func, ast.Name) or callee is not None or self.undefined_receiver(func):
            return self.call_package(callee, node)
        return self.call_method(node)

    def call_method(self, node: ast.Call) -> Binding | None:
        """A call of a method of a value of the kernel."""
        if not isinstance(func := node.func, ast.Attribute):
            raise self.no_call(node)
        name = func.attr
        match base := self.binding(func.value):
            case StructVal(definition=definition) if name in definition.methods:
                return self.inline(definition.module, definition.methods[name], node, base)
            case Expr():
                return self.call_step(base, func, node)
            case TensorVal(ref=ref) if name in WHOLE_REDUCTIONS:
                if self.owned and ref.type.rank == 1 and self.is_given(ref):
                    row = ast.Attribute(all_of(func.value), name, ast.Load())
                    return self.binding(located(ast.Call(row, node.args, node.keywords), node))
                text = ast.unparse(func.value)
                raise self.error(
                    node,
                    f"`{text}.{name}(...)` folds a whole tensor inside a loop: fold one row, as "
                    f"`{text}[i, :].{name}()`, or loop over its elements",
                )
        raise self.no_call(node)

    def call_step(self, base: Expr, func: ast.Attribute, node: ast.Call) -> Binding | None:
        """A call of a method of a scalar or a tile."""
        name = func.attr
        if name in COMPOSED and isinstance(base.type, TileType):
            return self.binding(spread(node, func.value, name))
        if base.dtype.kind is Kind.COMPLEX and name in COMPLEX_PARTS:
            raise self.error(node, f"`{name}` is an attribute of a complex value: write `z.{name}`")
        function = self.delegated(base, name)
        if name == "to" or function is not None:
            self.steps.append(Step(name, Span.of_method(self.module.file, node)))
        if method := getattr(self, f"method_{name}", None):
            return method(base, node)
        if function is not None:
            return self.delegated_call(function, base, node)
        if isinstance(base.type, Dtype):
            raise self.error(node, f"`{name}` is not a method of {base.type}: call the function form, `math.{name}(x)`")
        raise self.no_call(node)

    def no_call(self, node: ast.Call) -> CaptureError:
        return self.error(node, f"unsupported call `{ast.unparse(node.func)}(...)`")

    def called_type(self, func: ast.expr) -> Dtype | None:
        """The number type that a callee computes, as a parameter or a local holds one, else None."""
        if isinstance(func, ast.Call):
            value = self.binding(func)
        elif isinstance(func, ast.Name):
            value = TypeVal(self.types[func.id]) if func.id in self.types else self.env.get(func.id)
        else:
            return None
        return value.dtype if isinstance(value, TypeVal) else None

    def undefined_receiver(self, func: ast.expr) -> bool:
        """Whether nothing defines the `np` of `np.exp`, a call as unsupported as `foo(x)`."""
        match func:
            case ast.Attribute(value=ast.Name() as root):
                return (
                    root.id not in self.types
                    and self.module.lookup(root.id) is None
                    and self.module.sketch(root) is None
                )
        return False

    def call_package(self, callee: Sketch | None, node: ast.Call) -> Binding | None:
        """A call of a `krn` function, a number type (a conversion), or a Python builtin such as `abs`."""
        self.reject_host(node.func)
        if get_origin(callee) is cfp:
            return self.complex_from_parts(self.module.sketch_dtype(node.func), node)
        if get_origin(callee) is frac:
            return self.rational_from_parts(self.module.sketch_dtype(node.func), node)
        if dtype := self.typed(callee, node.func):
            return self.written_convert(dtype.dtype, self.expr(node.args[0]), node, node.args[0], node.func)
        name = getattr(callee, "__name__", None) or dotted(node.func)
        module = getattr(callee, "__module__", None)
        builtin = getattr(builtins, node.func.id, None) if isinstance(node.func, ast.Name) else None
        if (function := operation.aliased(callee if callee is not None else builtin)) is not None:
            return self.call_operation(function, node)
        if (vendor := VENDORS.get(module or "")) is not None and isinstance(callee, FunctionType):
            return self.vendor_call(vendor, callee, node)
        if method := getattr(self, f"call_{name}", None):
            return method(node)
        if (found := self.source_function(callee)) is not None:
            return self.call_function(found, node)
        raise self.unsupported_call(node)

    def unsupported_call(self, node: ast.Call) -> CaptureError:
        """The refusal of a call that is no krn function, no number type and no kernel of the module."""
        path = ast.unparse(node.func)
        if (reason := python_callable_refusal(operation_source.named_object(self.module, node.func), path)) is not None:
            return self.error(node, reason)
        message = f"unsupported call `{path}(...)`{self.stdlib_hint(path)}"
        if isinstance(node.func, ast.Name):
            return UnknownName(self.module.span(node), message, node.func.id)
        return self.error(node, message)

    def user_call(self, node: ast.Call) -> Binding | None:
        """A call of a plain Python function of the program, expanded where it is defined."""
        written = ast.unparse(node.func)
        function = operation_source.function_named(self.module, node.func)
        if function is not None and not hasattr(function, "__wrapped__") and function.__qualname__ == function.__name__:
            try:
                definition = operation_source.definition_of(function)
            except OSError:
                definition = None
            if definition is not None and function.__code__.co_name == function.__name__:
                return self.call_function(definition, node)
        if (reason := python_callable_refusal(function, written)) is not None:
            raise self.error(node, reason)
        message = f"`{written}(...)` is a Python function that krn does not expand, or a decorated one"
        raise self.error(node, f"{message}: decorate it with @kernel")

    def call_operation(self, function: FunctionType, node: ast.Call) -> Binding | None:
        """Expand a registered body, or capture a `where` whose arms are checked apart from it."""
        joined = operation.collective_of(function)
        if joined is not None and not self.frames and self.is_guarded():
            self.join(joined.name, joined.group, self.module.span(node))
        if len(node.args) > 4 and function is operation_source.named_function("krn.math.fma"):
            return self.expr(self.fused_chain(node))
        if (named := next((keyword for keyword in node.keywords if keyword.arg == "method"), None)) is not None:
            return self.method_call(function, node, named)
        return self.expand_call(*self.selected(function, node))

    def expand_call(self, function: FunctionType, node: ast.Call) -> Binding | None:
        """Expand a call whose keywords are its operands, by the capture's own rule or else by its rows."""
        if function is operation_source.named_function("krn.math.where"):
            return self.where_call(function, node)
        captured = {
            "krn.math._native_row": self.native_row_call,
            "krn.math.poly": self.poly_call,
            "krn.math.cheb": self.cheb_call,
        }
        for name, call in captured.items():
            if function is operation_source.named_function(name):
                return call(node)
        return self.expand_operation(function, node)

    def fused_chain(self, node: ast.Call) -> ast.Call:
        """`fma(a, b, c, d, e, ...)` as fused steps in the order written: `fma(fma(a, b, c), d, e)`."""
        if len(node.args) % 2 == 0:
            reason = "takes 3 operands and then pairs, a multiplier and a term; name a mode with `rounding=`"
            raise self.error(node, f"`fma` {reason}")
        folded = ast.Call(node.func, node.args[:3], node.keywords)
        for multiplier, term in zip(node.args[3::2], node.args[4::2], strict=True):
            folded = ast.Call(node.func, [located(folded, node), multiplier, term], node.keywords)
        return located(folded, node)

    def method_call(self, function: FunctionType, node: ast.Call, method: ast.keyword) -> Binding | None:
        """The call `node` in the version `method` names, or in the function's own where it names None."""
        rest = [keyword for keyword in node.keywords if keyword.arg != "method"]
        plain = located(ast.Call(node.func, node.args, rest), node)
        if (named := self.version_named(method.value)) is None:
            return self.call_operation(function, plain)
        if named not in (known := operation.methods(function)):
            names = " and ".join(f"`{name}`" for name in known)
            reason = f"has {names}, not `{named}`" if known else "has one version and takes no `method`"
            raise self.error(method.value, f"`{function.__name__}` {reason}")
        chosen, call = self.selected(function, plain)
        self.asked[call] = named
        result = self.expand_call(chosen, call)
        self.one_version(function, call, self.asked.pop(call))
        return result

    def call_breakpoint(self, node: ast.Call) -> None:
        if os.environ.get("PYTHONBREAKPOINT") == "0":
            return
        self.out.append(Breakpoint(span=self.module.span(node)))

    def call_print(self, node: ast.Call) -> None:
        if node.keywords:
            raise self.error(node, "`print` in a kernel takes values only: no `sep`, `end` or `file`")
        parts = [
            a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else self.expr(a) for a in node.args
        ]
        if any(isinstance(p, Expr) and isinstance(p.type, TileType | SliceType) for p in parts):
            raise self.error(node, "`print` takes scalars; index a tile or reduce it first")
        self.out.append(Print(tuple(parts), span=self.module.span(node)))

    def call_static_assert(self, node: ast.Call) -> None:
        reason, text = ast.literal_eval(node.args[1]), ast.unparse(node.args[0])
        try:
            holds = self.const_value(node.args[0], "a static_assert condition")
        except CaptureError as error:
            refusal = self.error(
                node, f"{error.message}; static_assert on {self.target.arch} checks `{text}`: {reason}"
            )
            raise (NeedsConstant(refusal, error.entries) if isinstance(error, NeedsConstant) else refusal) from None
        if not holds:
            raise self.error(node, f"static_assert failed on {self.target.arch}: `{text}` is false: {reason}")

    def operation_call(self, function: FunctionType, call: ast.Call) -> Expr:
        """The value of a call of a registered operation, bound by the operation's own parameters."""
        if not operation.registered(function):
            raise self.error(call, f"`{function.__qualname__}` is delegated to, but it is not an operation")
        return self.require_expr(self.call_operation(function, call), call)

    def call_native_only(self, node: ast.Call) -> NoReturn:
        """A call of `native_only(name)`, refused as the raise of it on a target with no row."""
        raise self.body_without_row(node, "native_only")

    def call_intercepted_by_capture(self, node: ast.Call) -> NoReturn:
        """A body that capture lowers at its call, refused on a target with no row as a missing row is."""
        raise self.body_without_row(node, "intercepted_by_capture")
