import ast
from abc import abstractmethod
from collections.abc import Iterable
from dataclasses import replace

from ...errors import CaptureError, Span
from ...frontend.atomic import AtomicOp, default_scope
from ...frontend.memory import Space
from ..dtypes import F32, I32, PY_BOOL, PY_COMPLEX, PY_FLOAT, PY_INT, U1, Dtype, Kind
from ..exceptions import LocalType, ReturnedDtype
from ..ir import (
    Assign,
    Atomic,
    Const,
    Effect,
    Expr,
    Fill,
    Intrinsic,
    Math,
    Op,
    SliceExpr,
    SliceType,
    Store,
    Sync,
    TensorRef,
    TileAssign,
    TileStore,
    TileType,
    Unary,
    Var,
    tile_shape,
)
from ..source import slice_args
from ..syntax import located, name_read
from ..whole.updates import CHANGES, changed
from .calls import Calls
from .names import dotted
from .operators import stores_as
from .scope import retype
from .sequences import names_none
from .values import Auto, Binding, FunctionVal, OperationVal, Packed, Seq, StructVal, TensorVal, TypeVal, Weak

FIXED_SEQUENCE = "a register sequence is fixed at capture: build a new one (`xs = [*xs, v]`)"


class Statements(Calls):
    """The statements of a kernel that assign, store, raise and return."""

    @abstractmethod
    def emit_yield(self, node: ast.Yield) -> None: ...

    def stmt_Expr(self, node: ast.Expr) -> None:
        if isinstance(node.value, ast.Constant):
            return
        if isinstance(node.value, ast.Yield):
            self.emit_yield(node.value)
            return
        if isinstance(node.value, ast.YieldFrom):
            self.stmt(self._delegated(node.value))
            return
        if isinstance(node.value, ast.Call) and dotted(node.value.func) == "block.sync":
            self.arguments(node.value, ())
            self.helper_barrier("block.sync")
            self.out.append(Sync(span=self.module.span(node)))
            return
        value = self.binding(node.value)
        if isinstance(value, Intrinsic | Atomic):
            self.out.append(Effect(value, span=self.module.span(node)))

    def stmt_Assert(self, node: ast.Assert) -> None:
        """`assert test, msg`, on every target; without a message the test's text stands in."""
        span = self.module.span(node)
        message = self.payload(node.msg) if node.msg is not None else ast.unparse(node.test)
        self.out.append(
            self.guard(Unary(U1, Op.NOT, self.condition(node.test), span=span), AssertionError, span, message)
        )

    def stmt_Pass(self, node: ast.Pass) -> None:
        pass

    def stmt_FunctionDef(self, node: ast.FunctionDef) -> None:
        """A `def` in a kernel body is a local helper, expanded at its calls and reading its scope."""
        self.env[node.name] = self.local_function(node)

    def stmt_Global(self, node: ast.Global | ast.Nonlocal) -> None:
        keyword = "nonlocal" if isinstance(node, ast.Nonlocal) else "global"
        raise self.error(node, f"`{keyword}` is not supported: return the new value and assign it")

    stmt_Nonlocal = stmt_Global

    def stmt_Return(self, node: ast.Return) -> None:
        if node.value is None or names_none(node.value):
            return
        value = self.binding(node.value)
        if not self.call_sites:
            self.entry_result(node.value, value)
        if isinstance(value, FunctionVal | OperationVal):
            raise self.error(node, "a local function cannot be returned: call it where it is defined")
        self.returned = value

    def entry_result(self, node: ast.expr, value: Binding | None) -> None:
        """Refuse the value an entry kernel returns where it is no array that the kernel fills."""
        text = ast.unparse(node)
        detail = ": store it into an array of one element, as `out = empty(1, dtype=T.f32)`"
        if isinstance(value, Expr) and isinstance(value.type, TileType):
            detail = (
                f": the tile `{text}` lives on chip, in one of {Space.on_chip()}, and does not outlive the launch; "
                "store it into an output array, e.g. `out[rows, cols] = tile`"
            )
        elif isinstance(value, TensorVal) and value.ref.space is Space.SHARED:
            detail = (
                f": the shared array `{text}` lives in block shared memory and does not outlive the launch; "
                "copy its values into an output array, e.g. `out[i] = scratch[i]`"
            )
        raise self.error(node, f"a kernel returns the arrays it fills or takes, and `{text}` is neither{detail}")

    def stmt_Assign(self, node: ast.Assign) -> None:
        target, *others = node.targets
        if others:
            raise self.error(node, f"`{ast.unparse(node)}` gives several targets one value: write a statement for each")
        self.assign(target, node.value, node)

    def stmt_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is None:
            raise self.error(node, "an annotated variable needs a value")
        try:
            declared = self.module.resolve(node.annotation, self.types)
        except CaptureError:
            declared = None
        if declared == PY_BOOL:
            declared = U1
        if isinstance(node.target, ast.Name) and isinstance(declared, Dtype) and declared not in (PY_INT, PY_FLOAT):
            value = self.expr(node.value)
            lifted = isinstance(value.type, TileType) and value.type.dtype == declared
            typed = value if lifted else self.exact(value, declared, node, f"variable `{node.target.id}`")
            self.assign_name(node.target.id, typed, node, self.module.span(node))
            return
        self.assign(node.target, node.value, node)

    def assign(self, target: ast.expr, value: ast.expr, node: ast.stmt) -> None:
        span = self.module.span(node)
        match target:
            case ast.Name(id=name):
                if not self.name_part(name, value, node):
                    self.assign_name(name, self.named_allocation(self.binding(value), name), node, span)
            case ast.Tuple(elts=names) if self.names_parts(names, value, node):
                pass
            case ast.Tuple(elts=names) | ast.List(elts=names):
                packed = self.binding(value)
                if isinstance(packed, Seq):
                    self.unpack(target, packed, node)
                    return
                if not (isinstance(packed, Packed) and len(packed.items) == len(names)):
                    raise self.error(target, f"cannot unpack `{ast.unparse(value)}` into {len(names)} names")
                for one, item in zip(names, packed.items, strict=True):
                    if not isinstance(one, ast.Name):
                        raise self.error(one, f"cannot assign to `{ast.unparse(one)}`")
                    self.assign_name(one.id, item, node, span)
            case ast.Subscript():
                if self.sequence_candidate(target.value):
                    raise self.error(target, FIXED_SEQUENCE)
                change = changed(target, value)
                if change is None or not self.update_shared(target, change, node):
                    self.store(target, self.expr(value), node, value)
            case _:
                raise self.error(target, f"cannot assign to `{ast.unparse(target)}`")

    def assign_name(self, name: str, value: Binding | None, node: ast.AST, span: Span) -> None:
        self.refuse_owned(name, node)
        self.refuse_rebound_sequence(name, value, node)
        self.maybe_unbound.pop(name, None)
        existing = self.env.get(name)
        if any(existing in (index, *(var for var, _ in axes)) for _, index, axes in self.item_loops):
            existing = None
        if not isinstance(existing, Var) and isinstance(value, Expr):
            value = self.seeded(value, node)
        if isinstance(value, TensorVal) and value.ref.space is Space.SHARED:
            self.shared_names[value.ref.path[0]] = name
        match value:
            case None:
                raise self.error(node, f"`{name}` is assigned a call that returns nothing")
            case Seq():
                self.env[name] = self.carried(name, value, existing, node, span)
            case (
                TensorVal() | StructVal() | FunctionVal() | OperationVal() | TypeVal() | Auto() | Expr(type=SliceType())
            ):
                self.env[name] = value
            case Packed():
                raise self.error(node, f"`{name}` cannot hold several values; unpack them: `a, b = ...`")
            case Const() | Math(type=Dtype(kind=Kind.COMPLEX, bits=0)) if self.assigned[name] == 1 and not isinstance(
                existing, Var
            ):
                self.env[name] = value
            case Expr(type=TileType() as tile):
                self.tiled = True
                if isinstance(existing, Var) and name in self.weak:
                    existing = self.retype(name, existing, tile.dtype, node) or existing
                if isinstance(existing, Var) and existing.type != tile:
                    raise self.error(
                        node,
                        f"tile `{name}` is {existing.dtype} {existing.shape}, cannot become {tile.dtype} {tile.shape}",
                    )
                var = existing if isinstance(existing, Var) else self.own(name, tile, node)
                self.out.append(TileAssign(var, value, span=span))
                if tile.dtype.is_py and isinstance(value, Fill):
                    self.weak[name] = Weak([(self.out, len(self.out) - 1)])
                if self.assigned[name] == 1:
                    self.note_whole(var, value)
                    self.note_opening(var, value)
            case Expr():
                if isinstance(existing, Var) and isinstance(existing.type, Dtype):
                    existing = self.retype(name, existing, value.dtype, node) or existing
                    var, value = (existing, self.exact(value, existing.type, node, f"variable `{name}`"))
                else:
                    var = self.own(name, value.type, node)
                    if isinstance(value, Const) and value.dtype.is_py:
                        self.weak[name] = Weak([])
                    if value.dtype.is_py and (
                        isinstance(value, Const) or (isinstance(value, Var) and value.name in self.literal_vars)
                    ):
                        self.literal_vars[var.name] = (
                            [value.value] if isinstance(value, Const) else self.literal_vars[value.name]
                        )
                self.out.append(Assign(var, value, span=span))
                self.held_params[var.name] = (*self.held_params.get(var.name, ()), *self.entry_params(value))
                if self.is_count(value):
                    self.launch_counts.add(var.name)
                else:
                    self.launch_counts.discard(var.name)
                if self.assigned[name] <= 1:
                    self.meanings[var.name] = value
                if name in self.weak:
                    if isinstance(value, Const):
                        self.weak[name].sites.append((self.out, len(self.out) - 1))
                    else:
                        del self.weak[name]

    def seeded(self, value: Expr, node: ast.AST) -> Expr:
        """`value` converted to the type an earlier capture found for the literal local set first at `node`."""
        dtype = self.local_types.get(self.module.span(node))
        if dtype is None or not value.dtype.is_py:
            return value
        if isinstance(value, Fill) and isinstance(value.value, Const):
            return replace(value, type=retype(value.type, dtype), value=self.literal_as(value.value, dtype, node))
        return self.coerce(value, dtype, node)

    def carried(self, name: str, value: Seq, existing: Binding | None, node: ast.AST, span: Span) -> Seq:
        """The sequence bound to `name`, its scalars held in locals when the name is bound again later.

        A loop or a branch may then rebind it to as many values, and the rebinding assigns each local: `h = [h[0] + a,
        h[1] + b]` carries the state of a hash from block to block."""
        news = [item for item in value.items if isinstance(item, Expr)]
        if self.holds(existing, name):
            olds = [item for item in existing.items if isinstance(item, Var)]
            if len(news) != len(value.items) or len(news) != len(olds):
                raise self.error(node, f"`{name}` holds {len(olds)} values, and is bound again to {len(value.items)}")
            nexts = [Var(old.type, self.fresh(f"{name}_next"), span=span) for old in olds]
            for following, new in zip(nexts, news, strict=True):
                self.locals[following.name] = following
                self.out.append(Assign(following, self.exact(new, following.type, node, f"`{name}`"), span=span))
            self.out.extend(Assign(old, following, span=span) for old, following in zip(olds, nexts, strict=True))
            return existing
        value = self.literals_typed(name, value, news, node, span)
        scalar = [
            item
            for item in value.items
            if isinstance(item, Expr) and isinstance(item.type, Dtype) and not item.type.is_py
        ]
        if self.assigned[name] < 2 or not scalar or len(scalar) != len(value.items):
            return self.settled_sequence(value, span)
        return self.held_scalars(name, value, scalar, span)

    def held_scalars(self, name: str, value: Seq, scalar: list[Expr], span: Span) -> Seq:
        """`value` with each of its scalars in a new local, which a later rebinding of `name` assigns."""
        held = [Var(item.type, self.fresh(f"{name}_{index}"), span=span) for index, item in enumerate(scalar)]
        for var, item in zip(held, scalar, strict=True):
            self.locals[var.name] = var
            self.owners[var.name] = name
            self.out.append(Assign(var, item, span=span))
        return Seq(tuple(held), value.name)

    def refuse_rebound_sequence(self, name: str, value: Binding | None, node: ast.AST) -> None:
        """Refuse to rebind a register sequence bound before the innermost runtime branch or loop.

        That code runs once, on one path or in one pass, and the other path or pass reads the sequence that was bound
        before."""
        if not self.sequences.active or name not in (entry := self.sequences.active[-1][1]):
            return
        if not (isinstance(value, Seq) or isinstance(entry[name], Seq)):
            return
        if isinstance(value, Seq) and self.holds(entry[name], name):
            return
        if isinstance(value, Seq) and (typed := self.literal_sequence_type(name, value, entry[name])) is not None:
            raise LocalType(self.literal_sequences[name], typed)
        raise self.error(
            node,
            f"`{name}` is a register sequence bound before this branch, and a runtime branch cannot rebind it: "
            "only one path runs, and the other path reads the sequence it would replace; select each element "
            "instead, as `a = x[5] if c else x[0]`"
            if self.sequences.active[-1][0] == "branch"
            else f"`{name}` is a register sequence bound before this loop, and a runtime loop cannot rebind it: its "
            "body is captured once, so the passes would not add up; loop over a tuple literal, "
            "`for m in (1, 2, 3):`, which unrolls the body",
        )

    def store(self, target: ast.Subscript, value: Expr, node: ast.AST, spelled: ast.expr | None = None) -> None:
        """Store `value` into the tensor `target` names; `spelled` is the expression an assignment wrote."""
        base = self.based(target.value)
        held = base if isinstance(base, TensorVal) else TensorVal(self.held_tensor(base, target.value))
        ref, items = held.ref, self.indices(target.slice, held.ref, target, held.fixed)
        self.refuse_sub_byte(node, f"a store into `{ast.unparse(target.value)}`", ref.type.dtype)
        self.written.add(ref.path)
        self.settle_pending(ref, value, node)
        if isinstance(spelled, ast.Call):
            self.refuse_stored_conversion(spelled, value, target.value, ref.type.dtype)
        if any(isinstance(i, SliceExpr) for i in items):
            self.store_tile(ref, self.squeezed(items, ref), value, node)
        else:
            self.store_element(ref, items, value, node)

    def refuse_stored_conversion(self, spelled: ast.Call, value: Expr, tensor: ast.expr, wanted: Dtype) -> None:
        """Refuse a conversion written as the whole value of a store that makes the same one.

        A store makes any number the float its tensor holds. An integer tensor converts less by itself, so there the
        conversion stays."""
        if (written := self.conversions.get(spelled)) is None:
            return
        made, found, target = written
        converts = found == wanted or stores_as(found, wanted)
        same = made is value and value.dtype == wanted and self.names_held_type(target, tensor)
        if same and converts and self.holds_floats(tensor):
            raise self.error(
                spelled,
                f"this conversion changes nothing: `{ast.unparse(tensor)}` holds floats in every call, and a store "
                f"makes a number the float it holds, as it does this {found} one; write the value alone",
            )

    def names_held_type(self, target: ast.expr, tensor: ast.expr) -> bool:
        """Whether `target` names the type `tensor` holds in every call where it does in this one.

        Such a type is the tensor's own `dtype`, the type parameter of its element, or one no argument chooses."""
        if isinstance(target, ast.Attribute) and target.attr == "dtype":
            return ast.unparse(target.value) == ast.unparse(tensor)
        annotation = param.annotation if (param := self.typed_parameter(tensor)) else None
        element = slice_args(annotation.slice)[0] if isinstance(annotation, ast.Subscript) else None
        own = element.id if isinstance(element, ast.Name) else None
        names = [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]
        return all(name == own or (name not in self.env and name not in self.types) for name in names)

    def settle_pending(self, ref: TensorRef, value: Expr, node: ast.AST) -> None:
        """Raise `ReturnedDtype` where `ref` is an output typed by its first typed store.

        A number that the kernel works out of plain numbers alone, as a count, is an i32 or an f32."""
        if len(ref.path) != 1 or ref.path[0] not in self.pending:
            return
        found = value.dtype
        if found.is_py and not isinstance(value, Const):
            found = {PY_FLOAT: F32, PY_INT: I32}.get(found, found)
        if found.is_py:
            raise self.error(
                node,
                f"`{ref.path[0]}` takes its element type from its first typed store, and this store is a Python "
                "number; store a typed value, or name the type with dtype=",
            )
        raise ReturnedDtype(ref.path[0], found)

    def store_element(self, ref: TensorRef, items: list[Expr], value: Expr, node: ast.AST) -> None:
        """Store one element of `ref`: a float rounded once to its type, a literal taking its type."""
        name, dtype = ".".join(ref.path), ref.type.dtype
        if isinstance(value.type, TileType | SliceType):
            raise self.error(node, f"cannot store a tile into a single element of `{name}`")
        value = self.rounded(value, dtype, node)
        found = value.dtype
        adopts = found.is_py and self.arith.common(found, dtype) == dtype
        if found != dtype and not adopts and not (found == PY_COMPLEX and dtype.is_complex):
            raise self.error(node, f"cannot store {value.type} into {dtype} tensor `{name}`")
        checked = tuple(self.checked_indices(ref, items, node))
        self.out.append(Store(ref, checked, self.coerce(value, dtype, node), span=self.module.span(node)))

    def store_tile(self, ref: TensorRef, slices: tuple[SliceExpr, ...], value: Expr, node: ast.AST) -> None:
        """Store a tile, or one number for each of its elements, rounded once to the tensor's float type."""
        name, dtype = ".".join(ref.path), ref.type.dtype
        value, want = self.rounded(value, dtype, node), TileType(dtype, tile_shape(slices))
        if not isinstance(value.type, TileType):
            value = Fill(want, value=self.coerce(value, dtype, node), span=self.module.span(node))
        if value.type != want:
            raise self.error(
                node, f"cannot store {value.dtype} tile {value.shape} into {dtype} slice {want.shape} of `{name}`"
            )
        self.tiled = True
        self.out.append(TileStore(ref, slices, value, span=self.module.span(node)))

    def update_shared(self, target: ast.expr, change: tuple[AtomicOp | None, ast.expr], node: ast.stmt) -> bool:
        """Do an update of an element that several passes of an `items` loop may reach as an atomic one.

        False where the place shows that it belongs to one pass alone, which then updates it as any store does."""
        if not isinstance(target, ast.Subscript) or not self.owned or self.sequence_candidate(target.value):
            return False
        held = self.based(target.value)
        if not isinstance(held, TensorVal) or held.ref.space is not Space.GLOBAL:
            return False
        items, (op, term) = self.indices(target.slice, held.ref, target, held.fixed), change
        if self.is_own(items):
            return False
        if op is None or any(isinstance(each, SliceExpr) for each in items):
            raise self.error(
                node,
                f"several passes of the `items` loop may change `{ast.unparse(target)}` at once, and a device adds to, "
                "subtracts from or compares only one element at a time without losing a change: loop with `items` over "
                f"the elements of `{ast.unparse(target.value)}` and fold in each pass what it takes",
            )
        self.refuse_sub_byte(node, f"the update of `{ast.unparse(target)}`", held.ref.type.dtype)
        self.update_element(held.ref, items, (op, term), node)
        return True

    def update_element(
        self, ref: TensorRef, items: list[Expr], change: tuple[AtomicOp, ast.expr], node: ast.stmt
    ) -> None:
        """Do the update `node` of one element as an atomic operation with a term."""
        (op, term), dtype, span = change, ref.type.dtype, self.module.span(node)
        self.check_update(f"`{ast.unparse(node)}`, which several passes may do at once,", op, dtype, node)
        value = self.rounded(self.expr(term), dtype, node)
        value = self.exact(value, dtype, node, f"what `{ast.unparse(node)}` takes")
        self.written.add(ref.path)
        self.settle_pending(ref, value, node)
        place = tuple(self.checked_indices(ref, items, node))
        self.updates.add(span)
        update = Atomic(dtype, op, ref, place, value, None, scope=default_scope(ref.space), span=span)
        self.out.append(Effect(update, span=span))

    def is_own(self, place: Iterable[Expr]) -> bool:
        """Whether the element at `place` belongs to one pass of the `items` loop around alone."""
        return self.standing().tells_apart([each for each in place if not isinstance(each, SliceExpr)])

    def stmt_AugAssign(self, node: ast.AugAssign) -> None:
        self.refuse_augmented(node)
        match node.target:
            case ast.Name(id=name) if isinstance(part := self.env.get(name), TensorVal) and part.fixed:
                whole = ast.Subscript(name_read(name), ast.Slice(), ast.Store())
                node = located(ast.AugAssign(whole, node.op, node.value), node)
        if self.update_shared(node.target, (CHANGES.get(type(node.op)), node.value), node):
            return
        match node.op, node.value:
            case ast.Add(), ast.BinOp(op=ast.MatMult()) as product if not self.holds_fewer_axes(node.target):
                self.accumulate_product(node, product)
                return
        current, operand = self.update_operands(node)
        new = self.operate(type(node.op), current, operand, node)
        if isinstance(node.target, ast.Subscript):
            self.store(node.target, new, node)
        elif isinstance(node.target, ast.Name):
            self.assign_name(node.target.id, new, node, self.module.span(node))

    def holds_fewer_axes(self, target: ast.expr) -> bool:
        """Whether `target` names a number or one row of values, which a product of two tiles never adds to."""
        held = self.env.get(target.id) if isinstance(target, ast.Name) else None
        return isinstance(held, Expr) and not (isinstance(held.type, TileType) and len(held.type.shape) == 2)

    def refuse_augmented(self, node: ast.AugAssign) -> None:
        """Refuse an augmented assignment to a register sequence's element, and `@=`."""
        if isinstance(node.target, ast.Subscript) and self.sequence_candidate(node.target.value):
            raise self.error(node.target, FIXED_SEQUENCE)
        if isinstance(node.op, ast.MatMult):
            raise self.error(node, "`@=` is not supported; write `acc += a @ b`")

    def stmt_Raise(self, node: ast.Raise) -> None:
        match node.exc:
            case ast.Name("NotImplementedError") | ast.Call(ast.Name("NotImplementedError")) if self.operations:
                raise self.native_only(node)
            case ast.expr() as exc if node.cause is None or names_none(node.cause):
                self.out.append(self.new_error(node, exc))
            case _:
                raise self.error(node, "a kernel handles no error, so it raises a new one: `raise ValueError(...)`")
