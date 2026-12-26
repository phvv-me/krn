import ast
import cmath
import copy
import inspect
import math
import sys
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import FunctionType, MappingProxyType

from ..._internals import operation, operation_source
from ..._internals.math_constant import MathConstant
from ...errors import ConstantOverflowError, Span
from ...facts.targets import kernel_facts
from ...frontend.memory import Space
from ...frontend.records import AUTO, storage_axes
from ...frontend.tensor import Tensor
from ...frontend.tile import Tile
from ...types.info import info
from ...types.method import VERSIONS
from ..around import Around
from ..binding import default_values
from ..dtypes import (
    I32,
    PY_FLOAT,
    PY_INT,
    U1,
    U32,
    U64,
    Dtype,
    Kind,
    Sketch,
    denominator_of,
    from_sketch,
    is_sketch_type,
)
from ..exceptions import NeedsConstant
from ..ir import (
    Assign,
    Binary,
    Cast,
    Const,
    Dim,
    Expr,
    Fn,
    Intrinsic,
    Load,
    Select,
    SliceExpr,
    SliceType,
    TensorRef,
    TileLoad,
    TileType,
    Transpose,
    Var,
    tile_shape,
)
from ..slices import AxisPart
from ..source import KERNEL_DECORATORS, FuncOrClass, Module, decorators
from ..space import BINARY, nested
from ..syntax import all_of, located, spelled
from ..views import root, uses
from .operators import Operators, union_members
from .values import (
    ABSENT,
    AUTO_VALUE,
    Absent,
    Binding,
    FunctionVal,
    IntrinsicSpec,
    OperationVal,
    Seq,
    StructVal,
    TensorVal,
    TypeVal,
    VersionVal,
    lambda_definition,
)

HOST_MODULE = "krn.runtime.host"


UNBOUND_READS = {
    "branch": ("only one path of a runtime branch assigns it", "assign it before the branch"),
    "loop": ("the loop may run no pass", "assign it before the loop"),
    "try": ("a `try` body may raise before it assigns the name", "assign it before the try"),
    "target": ("a runtime loop sets its variable only when a pass runs", "read the variable inside the loop"),
}


CELLS = (
    ("thread", "index"),
    ("block", "index"),
    ("block", "dim"),
    ("grid", "dim"),
)


INTRINSICS = {
    "grid.thread_rank": IntrinsicSpec(U64),
    "grid.num_threads": IntrinsicSpec(U64),
    "grid.block_rank": IntrinsicSpec(U32),
    "grid.num_blocks": IntrinsicSpec(U32),
    "block.thread_rank": IntrinsicSpec(U32),
    "block.num_threads": IntrinsicSpec(U32),
    **{f"{scope}.{field}.{axis}": IntrinsicSpec(U32) for scope, field in CELLS for axis in "xyz"},
    "warp.size": IntrinsicSpec(PY_INT),
    "warp.lane": IntrinsicSpec(U32),
    "warp.index": IntrinsicSpec(U32),
    **{
        f"warp.{name}": IntrinsicSpec(None, ("x", second), ("width", "mask"))
        for name, second in (("shfl", "src"), ("shfl_up", "delta"), ("shfl_down", "delta"), ("shfl_xor", "lane_mask"))
    },
    "warp.ballot": IntrinsicSpec(U64, ("predicate",), ("mask",)),
    **{
        f"warp.reduce_{name}": IntrinsicSpec(None, ("x",), ("mask",), types=(I32, U32))
        for name in ("add", "min", "max", "and", "or", "xor")
    },
    **{f"warp.{name}": IntrinsicSpec(U1, ("predicate",), ("mask",)) for name in ("all", "any")},
    "warp.match_any": IntrinsicSpec(U64, ("x",), ("mask",)),
    "warp.active_mask": IntrinsicSpec(U64),
    "warp.sync": IntrinsicSpec(U32, (), ("mask", "width"), default_width=1),
    "block.sync": IntrinsicSpec(U32),
    "block.count": IntrinsicSpec(U32, ("predicate",)),
    "block.all": IntrinsicSpec(U1, ("predicate",)),
    "block.any": IntrinsicSpec(U1, ("predicate",)),
    "grid.sync": IntrinsicSpec(U32),
    "thread.fence_proxy_async": IntrinsicSpec(U32),
}


LITERALS: dict[type, Dtype] = {bool: U1, int: PY_INT, float: PY_FLOAT}


COMPLEX_PARTS = {"real": Fn.REAL, "imag": Fn.IMAG}


RATIONAL_PARTS = {"num": Fn.REAL, "den": Fn.IMAG}


def is_integer(value: Expr) -> bool:
    return isinstance(value.type, Dtype) and (value.type.is_int or value.type == PY_INT)


def type_limit(dtype: Dtype, name: str) -> float | None:
    """The fact `name` of an integer or a float type, as a kernel reads it: `x.dtype.eps`, `D.bits`."""
    return getattr(info(dtype), name, None) if dtype.is_int or dtype.is_float else None


def element_name(annotation: ast.expr | None) -> str | None:
    """`F` in the annotation `Matrix[F, M, K]`, `Vector[F]` or `F`."""
    match annotation:
        case (
            ast.Subscript(slice=ast.Tuple(elts=[ast.Name(id=name), *_]))
            | ast.Subscript(slice=ast.Name(id=name))
            | ast.Name(id=name)
        ):
            return name
    return None


def generic_names(fn: ast.FunctionDef) -> set[str]:
    """The names of the type variables that a function declares, such as `F` in `cbrt[F: FloatingPoint]`."""
    return {p.name for p in fn.type_params if isinstance(p, ast.TypeVar)}


def whole_axes(index: ast.expr, rank: int) -> list[ast.expr]:
    """The indices of a subscript, one an axis: an axis it does not name is taken whole, as in NumPy."""
    named = list(index.elts) if isinstance(index, ast.Tuple) else [index]
    return [*named, *(located(ast.Slice(), index) for _ in range(rank - len(named)))]


def dotted(node: ast.expr) -> str | None:
    match node:
        case ast.Name(id=name):
            return name
        case ast.Attribute(value=base, attr=attr) if head := dotted(base):
            return f"{head}.{attr}"
    return None


class Names(Operators):
    """What a name, an attribute or a subscript of a kernel reads."""

    @abstractmethod
    def intrinsic(
        self, path: str, args: Sequence[ast.expr], node: ast.AST, keywords: Sequence[ast.keyword] = ()
    ) -> Intrinsic: ...

    @abstractmethod
    def sequence_candidate(self, node: ast.expr, *, ranges: bool = False) -> bool: ...

    @abstractmethod
    def sequence_index(self, sequence: Seq, node: ast.Subscript) -> Binding: ...

    def visit_Constant(self, node: ast.Constant) -> Expr | Absent | VersionVal:
        value = node.value
        if value is None:
            return ABSENT
        if isinstance(value, str) and value in VERSIONS:
            return VersionVal(value)
        if isinstance(value, float | complex):
            self._refuse_infinite(node, value)
        if isinstance(value, complex):
            return self.complex_literal(value, self.module.span(node))
        if isinstance(value, bool | int | float):
            return Const(LITERALS[type(value)], value, span=self.module.span(node))
        raise self.error(node, f"unsupported literal {value!r}")

    def _refuse_infinite(self, node: ast.Constant, value: float | complex) -> None:
        """Refuse a literal beyond every float type, which Python reads as infinity."""
        if not cmath.isfinite(value):
            raise self.error(
                node,
                "this literal is beyond every float type and reads as infinity: write `krn.math.inf` for infinity",
                ConstantOverflowError,
            )

    def visit_Name(self, node: ast.Name) -> Binding:
        name = node.id
        if name in self.weak and name != self.augmenting:
            self.weak[name].read = True
        if name in self.env and name not in self.maybe_unbound:
            held = self.env[name]
            if isinstance(held, Var) and held.name in self.owned and not self.indexing:
                return Cast(PY_INT, held, span=self.module.span(node))
            return self.part(node, held) if isinstance(held, TensorVal) and held.fixed else held
        self.refuse_unbound(node)
        if name in self.types:
            return TypeVal(self.types[name])
        if (found := self.module.lookup(name)) and isinstance(found[1], ast.FunctionDef):
            return FunctionVal(found[0], found[1])
        return self.package_value(node)

    def refuse_unbound(self, node: ast.Name) -> None:
        """Refuse a name that only some paths bind before it is read, as a sequence of a branch is."""
        if ended := self.sequences.ended.get(node.id):
            kind, entries = ended
            error = self.error(
                node,
                f"`{node.id}` is a register sequence bound inside a runtime {kind}, and it ends with that {kind}: its "
                "elements exist only where that code ran; bind each element before the statement and select between "
                "them, as `a = x[5] if c else x[0]`",
            )
            raise NeedsConstant(error, entries) if entries else error
        if kind := self.maybe_unbound.get(node.id):
            reason, fix = UNBOUND_READS[kind]
            raise self.error(node, f"`{node.id}` may be unbound here: {reason}; {fix}")

    def number_part(self, node: ast.Attribute) -> Expr | None:
        """A part of a complex value or of a fraction (`z.real`, `q.num`), or None for any other attribute."""
        if node.attr in COMPLEX_PARTS and (value := self.complex_value(node.value)) is not None:
            return self.complex_math(COMPLEX_PARTS[node.attr], value, node)
        if node.attr in RATIONAL_PARTS and (value := self.complex_value(node.value, Kind.RATIONAL)) is not None:
            part = self.complex_math(RATIONAL_PARTS[node.attr], value, node)
            return self.convert(denominator_of(value.dtype), part, node) if node.attr == "den" else part
        return None

    def visit_Attribute(self, node: ast.Attribute) -> Binding:
        if (part := self.number_part(node)) is not None:
            return part
        if isinstance(node.value, ast.Call) and self.module.sketch(node.value.func) is info:
            return self.limit_of(node.value, node)
        cells = {f"{s}.{f}" for s, f in CELLS}
        if isinstance(node.value, ast.Call) and (cell := dotted(node.value.func)) in cells:
            self.arguments(node.value, ())
            if node.attr not in "xyz" or len(node.attr) != 1:
                raise self.error(node, f"`{cell}()` has axes x, y and z")
            return self.intrinsic(f"{cell}.{node.attr}", [], node)
        path = dotted(node)
        root = (path or "").split(".")[0]
        if node.attr == "T" and (path is None or root in self.env):
            return self.transposed(node)
        if root not in self.env:
            if path and (path in INTRINSICS or path in cells):
                base, _, axis = path.rpartition(".")
                call = f"{base}().{axis}" if base in cells else f"{path}()"
                raise self.error(node, f"`{path}` is a function; write `{call}`")
            if root == "target" and isinstance(node.value, ast.Name):
                return self.target_fact(node)
            return self.package_value(node)
        base = self.based(node.value) if node.attr == "shape" else self.binding(node.value)
        match base:
            case StructVal() if node.attr in base.fields:
                return base.fields[node.attr]
            case StructVal() if node.attr == "representation" and storage_axes(base.definition.name):
                return base
            case StructVal() if node.attr == "dtype" and storage_axes(base.definition.name):
                buffer = base.fields["values"]
                assert isinstance(buffer, TensorVal)
                return TypeVal(buffer.ref.type.dtype)
            case TensorVal(ref=ref) if node.attr == "dtype":
                return TypeVal(ref.type.dtype)
            case _ if node.attr == "shape" and (extents := self.extents(base, self.module.span(node))) is not None:
                return Seq(extents, "")
            case Expr() if node.attr == "dtype":
                return TypeVal(base.dtype)
            case TypeVal(dtype=dtype) if node.attr == "fp" and (wide := self.held_float(dtype)) is not None:
                return TypeVal(wide)
            case TypeVal(dtype=dtype) if (limit := type_limit(dtype, node.attr)) is not None:
                return Const(PY_FLOAT if isinstance(limit, float) else PY_INT, limit, span=self.module.span(node))
        raise self.error(node, f"`{ast.unparse(node.value)}` has no attribute `{node.attr}`")

    def limit_of(self, call: ast.Call, node: ast.Attribute) -> Const:
        """`T.info(x.dtype).max`: a limit of a number type, a weak number that adopts the type it meets."""
        element = self.binding(call.args[0])
        limit = getattr(info(element.dtype), node.attr, None) if isinstance(element, TypeVal) else None
        if limit is None:
            raise self.error(node, f"`{ast.unparse(call)}` has no limit `{node.attr}`: it takes a number type")
        return Const(PY_FLOAT if isinstance(limit, float) else PY_INT, limit, span=self.module.span(node))

    def transposed(self, node: ast.Attribute) -> Binding:
        """`x.T`: a struct's field of that name, else a matrix or a tile with its two axes swapped."""
        base = self.binding(node.value)
        if isinstance(base, StructVal) and "T" in base.fields:
            return base.fields["T"]
        tile = self.whole(base, node.value)
        if not isinstance(tile.type, TileType) or len(tile.shape) != 2:
            raise self.error(
                node, f"`.T` swaps the axes of a matrix or a tile of two, not of `{ast.unparse(node.value)}`"
            )
        return self.swapped(tile, node)

    def target_fact(self, node: ast.Attribute) -> Const:
        """A fact of `kernel_facts()` as a constant, such as `target.warp_size`."""
        value = getattr(self.target, node.attr, None) if node.attr in kernel_facts() else None
        if not isinstance(value, bool | int):
            raise self.error(
                node,
                f"`target.{node.attr}` is no number or flag of {self.target.arch} that a kernel reads, such as "
                "`target.warp_size`",
            )
        return Const(U1 if isinstance(value, bool) else PY_INT, value, span=self.module.span(node))

    def package_value(self, node: ast.Name | ast.Attribute) -> Binding:
        """A name from `krn` used as a value: a number type, a selector or `AUTO`, but never `host`."""
        self.reject_host(node)
        path, found = dotted(node) or ast.unparse(node), self.module.sketch(node)
        if found is AUTO:
            return AUTO_VALUE
        if typed := self.typed(found, node):
            return typed
        if (function := self.registered_operation(node)) is not None:
            return OperationVal(function)
        if (written := self.source_function(found)) is not None and isinstance(written[1], ast.FunctionDef):
            return FunctionVal(written[0], written[1])
        if isinstance(found, float) and (math.isfinite(found) or path.rpartition(".")[2] in ("inf", "nan")):
            return Const(PY_FLOAT, found, span=self.module.span(node))
        if isinstance(found, int) and not isinstance(found, bool):
            return Const(PY_INT, found, span=self.module.span(node))
        if found is None and path in self.module.variables:
            return self.module_constant(path, node)
        if found is None and (constant := self.module.imported_constant(path)) is not None:
            return self.written_constant(path, constant, node)
        if found is None:
            raise self.error(node, f"undefined name `{path}`{self.stdlib_hint(path)}")
        raise self.error(node, f"`{path}` cannot be used as a value in a kernel")

    def module_constant(self, path: str, node: ast.AST) -> Binding:
        """The number or tuple of numbers a module constant writes; another module variable is refused."""
        if (written := self.module.constants.get(path)) is None:
            raise self.error(
                node,
                f"`{path}` is a module variable that holds no number and no tuple of numbers: pass it as an argument",
            )
        return self.written_constant(path, written, node)

    def written_constant(self, path: str, written: ast.expr, node: ast.AST) -> Binding:
        """A module constant from its text: a number, or a tuple of them, nested to any depth, as a sequence."""
        if isinstance(written, ast.Tuple):
            return Seq(tuple(self.written_constant(path, part, node) for part in written.elts), path)
        return self.expr(ast.copy_location(copy.copy(written), node))

    @staticmethod
    def stdlib_hint(path: str) -> str:
        """Why a name of the standard library is undefined in a kernel, and what stands in for it."""
        module = path.split(".")[0]
        if module == "math":
            return "; write `from krn import math`, since the standard library's math computes on the host"
        return "; a kernel cannot call the standard library" if module in sys.stdlib_module_names else ""

    def reject_host(self, node: ast.expr) -> None:
        path = dotted(node) or ast.unparse(node)
        if inspect.ismodule(named := self.module.known(path.split(".")[0])) and named.__name__ == HOST_MODULE:
            raise self.error(node, f"`{path}` is host-only and cannot be used in a kernel")

    def refuse_sub_byte(self, node: ast.AST, what: str, dtype: Dtype) -> None:
        """Refuse `what` on elements of a sub-byte integer type, which a device array holds packed."""
        if dtype.sub_byte:
            raise self.error(
                node,
                f"{what} is not built for {dtype} elements, which share a byte: copy them into an i8 or wider tensor",
            )

    def tensor(self, node: ast.expr) -> TensorRef:
        return self.held_tensor(self.binding(node), node)

    def based(self, node: ast.expr) -> Binding | None:
        """What an index, a length or a shape is taken of.

        A row `x[i]`, or a name for one, is a view of its tensor there, as in NumPy: it shows what is written later and
        takes what is stored in it."""
        match node:
            case ast.Name(id=name) if name not in self.maybe_unbound:
                held = self.env.get(name)
                if isinstance(held, TensorVal):
                    return held
                if isinstance(held, Var) and held.name in self.parts:
                    return self.parts[held.name]
            case ast.Subscript(value=value) if not self.sequence_candidate(value):
                held = self.based(value)
                if isinstance(held, TensorVal) and (part := self.taken(held, node)) is not None:
                    return part
        return self.binding(node)

    def taken(self, held: TensorVal, node: ast.Subscript) -> TensorVal | None:
        """The view that a subscript of `held` leaves whole axes of; None for an element or a window."""
        places = dict(zip(held.free, whole_axes(node.slice, len(held.free)), strict=False))
        named = {axis: place for axis, place in places.items() if ast.unparse(place) != ":"}
        if len(named) == len(places) or any(isinstance(place, ast.Slice) for place in named.values()):
            return None
        indexes = {axis: self.expr(place) for axis, place in named.items()}
        if not all(map(is_integer, indexes.values())):
            return None
        counted = {axis: AxisPart(self, held.ref, axis, node).place(held.ref, place) for axis, place in indexes.items()}
        return TensorVal(held.ref, {**held.fixed, **counted})

    def part(self, node: ast.Name, held: TensorVal) -> Binding:
        """The values that a name for a part of a tensor shows where it is read."""
        return self.read(held, all_of(node))

    def kept(self, place: Expr, node: ast.AST) -> Expr:
        """An index as it is now, held in a local where a later statement may change what it reads."""
        if not any(isinstance(e, Load) or (isinstance(e, Var) and e.name in self.owners) for e in nested(place)):
            return place
        var = self.own("_place", place.type, node)
        self.out.append(Assign(var, place, span=self.module.span(node)))
        return var

    def names_once(self, name: str) -> bool:
        """Whether the function binds `name` at one place alone; `name += 1` changes what it stands for."""
        return self.function is not None and self.assigned[name] - uses(self.function).added.get(name, 0) == 1

    def name_part(self, name: str, value: ast.expr, node: ast.stmt) -> bool:
        """Bind `name` to a part of a tensor as a view of it, and say whether it was one.

        Where the function also reads the whole part and nothing writes the tensor, a tile holds its values."""
        if not isinstance(value, ast.Subscript) or not self.names_once(name):
            return False
        held = self.based(value)
        if not isinstance(held, TensorVal) or held.ref.type.dtype.sub_byte or self.function is None:
            return False
        view = TensorVal(held.ref, {axis: self.kept(place, node) for axis, place in held.fixed.items()})
        found = uses(self.function)
        if name in found.indexed or (root(value) in found.changed and name not in found.stepped):
            self.assign_name(name, view, node, self.module.span(node))
            return True
        self.assign_name(name, self.binding(value), node, self.module.span(node))
        if isinstance(tile := self.env[name], Var) and name not in found.stepped:
            self.parts[tile.name] = view
        return True

    def names_parts(self, names: Sequence[ast.expr], value: ast.expr, node: ast.stmt) -> bool:
        """Bind each of `names` to a part of a tensor, as `a, b = x[i], y[i]` does, if all of them are."""
        if not isinstance(value, ast.Tuple) or len(value.elts) != len(names):
            return False
        pairs = [(each.id, part) for each, part in zip(names, value.elts, strict=True) if isinstance(each, ast.Name)]
        if len(pairs) != len(names) or not all(self.names_once(name) for name, _ in pairs):
            return False
        if not all(isinstance(part, ast.Subscript) and isinstance(self.based(part), TensorVal) for _, part in pairs):
            return False
        return all(self.name_part(name, part, node) for name, part in pairs)

    def held_tensor(self, value: Binding | None, node: ast.expr) -> TensorRef:
        """The tensor that `node` is bound to, as `value`."""
        if isinstance(value, Absent):
            raise self.absent_read(node)
        if not isinstance(value, TensorVal):
            instead = ""
            if isinstance(node, ast.Attribute) and node.attr == "T":
                instead = f": index `{ast.unparse(node.value)}` with its axes swapped"
            raise self.error(node, f"`{ast.unparse(node)}` is not a tensor{instead}")
        return value.ref

    def visit_Subscript(self, node: ast.Subscript) -> Binding:
        span = self.module.span(node)
        if isinstance(constant := self.module.sketch(node.value), MathConstant):
            return self.math_constant(constant, node)
        if (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and not isinstance(node.slice, ast.Slice)
        ):
            held = self.based(node.value.value)
            if (extents := self.extents(held, span)) is None:
                raise self.error(node.value.value, f"`{ast.unparse(node.value.value)}` is not a tensor")
            axis = self.const_value(node.slice, "a shape index")
            if not isinstance(axis, int) or not -len(extents) <= axis < len(extents):
                name = held.definition.name if isinstance(held, StructVal) else f"`{ast.unparse(node.value.value)}`"
                raise self.error(node, f"{name} has {len(extents)} axes, no axis {axis}")
            return extents[axis]
        base = self.based(node.value)
        if isinstance(base, Seq):
            return self.sequence_index(base, node)
        return self.read(base if isinstance(base, TensorVal) else TensorVal(self.held_tensor(base, node.value)), node)

    def read(self, held: TensorVal, node: ast.Subscript) -> Expr:
        """The element or the tile that a subscript of a tensor or of a view of one reads."""
        ref, span = held.ref, self.module.span(node)
        items = self.indices(node.slice, ref, node, held.fixed)
        if any(isinstance(i, SliceExpr) for i in items):
            self.refuse_sub_byte(node, f"a tile of `{ast.unparse(node.value)}`", ref.type.dtype)
            slices = self.squeezed(items, ref)
            self.tiled = True
            return TileLoad(TileType(ref.type.dtype, tile_shape(slices)), ref, slices, span=span)
        return Load(ref.type.dtype.widened, ref, tuple(self.checked_indices(ref, items, node)), span=span)

    def indices(
        self, node: ast.expr, ref: TensorRef, whole: ast.expr, fixed: Mapping[int, Expr] = MappingProxyType({})
    ) -> list[Expr]:
        """The index list of a subscript: all scalars (one element) or all slices (a tile).

        fixed: the places at which a view of the tensor, whose subscript this is, holds some axes."""
        rank, elements = ref.type.rank, whole_axes(node, ref.type.rank - len(fixed))
        if (given := len(elements) + len(fixed)) != rank:
            raise self.error(whole, f"tensor `{'.'.join(ref.path)}` has {rank} axes but {given} indices were given")
        axes = [axis for axis in range(rank) if axis not in fixed]
        parts = [AxisPart(self, ref, axis, element) for axis, element in zip(axes, elements, strict=True)]
        saved, self.indexing = self.indexing, True
        try:
            values = [part.lanes() if isinstance(part.node, ast.Slice) else self.expr(part.node) for part in parts]
        finally:
            self.indexing = saved
        places = {part.axis: part.place(ref, value) for part, value in zip(parts, values, strict=True)}
        return [fixed[axis] if axis in fixed else places[axis] for axis in range(rank)]

    def standing(self) -> Around:
        """The loops and the tests around what is captured now."""
        items: tuple[tuple[Var, Expr], ...] = ()
        if self.owned:
            total, index, components = self.item_loops[-1]
            items = components or ((index, total),)
        guards = (*self.guards, *self.passed, *(() if self.lane_guard is None else (self.lane_guard,)))
        tests = tuple(each for each in guards if each.type == U1 and each not in self.item_bounds)
        return Around(
            above=self.filled,
            fixed=self.entry_names,
            items=items,
            meanings=self.meanings,
            ranges=self.passing,
            tests=tests,
        )

    def squeezed(self, items: list[Expr], ref: TensorRef) -> tuple[SliceExpr, ...]:
        """Every axis of a subscript as a slice: a scalar index becomes a squeezed one of extent 1."""

        def squeezed(axis: int, index: Expr) -> SliceExpr:
            inside = self.owned_in_range(index, self.axis_extent(ref, axis, index.span))
            return SliceExpr(SliceType(1), index, span=index.span, squeeze=True, inside=inside)

        return tuple(i if isinstance(i, SliceExpr) else squeezed(axis, i) for axis, i in enumerate(items))

    def extents(self, value: Binding | None, span: Span) -> tuple[Binding, ...] | None:
        """The extent of every axis of a tensor, a matrix or a tile, None for a value that has no shape."""
        match value:
            case TensorVal(ref=ref):
                return tuple(self.axis_extent(ref, axis, span) for axis in value.free)
            case StructVal() if axes := storage_axes(value.definition.name):
                return tuple(value.fields[axis] for axis in axes)
            case Expr(type=TileType()):
                return tuple(Const(PY_INT, extent, span=span) for extent in value.shape)
        return None

    def worked(self, text: str, named: dict[str, Binding], node: ast.AST) -> Expr:
        """The value of the expression that `text` spells over the values `named`."""
        with self.bindings(named):
            return self.expr(spelled(text, node))

    def whole_extent(self, ref: TensorRef, axis: int, node: ast.AST | Span) -> int:
        """The length of an axis, which the launch supplies once `NeedsConstant` asks it to (W3)."""
        if ref.space is Space.SHARED:
            return ref.extent
        if (allocated := self.returned_shapes.get(ref.path[0])) is not None and len(ref.path) == 1:
            if (length := self.whole_count(allocated[axis], node)) is None:
                raise self.error(node, "a slice of a returned array needs a length that the launch supplies")
            return length
        name = ".".join(ref.path)
        if type(found := self.values.get(key := f"{name}.shape.{axis}")) is not int:
            message = (
                f"a slice with no upper bound reaches the end of axis {axis} of `{name}`, whose extent is a "
                "capture-time constant only where the launch supplies it from the array, and none did. Instead: write "
                "the upper bound, as `:n` with an int argument n"
            )
            raise NeedsConstant(self.error(node, message), (key,))
        return found

    def element(self, node: ast.expr) -> Binding:
        value = self.binding(node)
        if value is None:
            raise self.error(node, "a sequence element must have a value")
        return value

    @staticmethod
    def source_function(callee: Sketch | None) -> tuple[Module, FuncOrClass] | None:
        """The source of a `@kernel` function or a `@struct` that `krn` or a file it imports defines."""
        if not (inspect.isfunction(callee) or inspect.isclass(callee)):
            return None
        try:
            file = inspect.getsourcefile(callee)
        except TypeError:
            return None
        if file is None:
            return None
        module = Module.read(Path(file))
        found = module.lookup(callee.__name__)
        if found and (KERNEL_DECORATORS | {"struct"}) & set(decorators(found[1])):
            return found
        return None

    def registered_operation(self, node: ast.expr) -> FunctionType | None:
        """The operation that `node` names, found by the function object, whatever name the program gives it."""
        if isinstance(node, ast.Name) and isinstance(held := self.env.get(node.id), OperationVal):
            return held.operation
        if self.bound_here(node):
            return None
        function = operation_source.function_named(self.module, node)
        if function is None:
            function = self.module.sketch(node)
        return function if isinstance(function, FunctionType) and operation.registered(function) else None

    def bound_here(self, func: ast.expr) -> bool:
        """Whether the root name of a callee is a local or a parameter, which shadows any module name."""
        root = func
        while isinstance(root, ast.Attribute):
            root = root.value
        return isinstance(root, ast.Name) and (root.id in self.env or self.assigned[root.id] > 0)

    def user_function(self, node: ast.Call) -> bool:
        """Whether a call names a plain Python function outside krn, which no dispatch by name may take (N2)."""
        if self.bound_here(node.func):
            return False
        function = operation_source.function_named(self.module, node.func)
        return function is not None and function.__module__.partition(".")[0] != "krn"

    @staticmethod
    def declared_dtype(module: Module, annotation: ast.expr) -> Dtype | None:
        """The first member of an annotation, which may be a union, that is a number type; None without one."""
        return next((from_sketch(s) for s in map(module.sketch, union_members(annotation)) if is_sketch_type(s)), None)

    def container_union(self, module: Module, annotation: ast.expr | None) -> Dtype | None:
        """The element type of a union such as `u32 | Tile[u32]`, or None for any other annotation."""
        if annotation is None or len(members := union_members(annotation)) == 1:
            return None
        heads = [module.sketch(member.value) for member in members if isinstance(member, ast.Subscript)]
        return self.declared_dtype(module, annotation) if Tile in heads or Tensor in heads else None

    def scalar_annotated(self, fn: ast.FunctionDef, param: ast.arg) -> bool:
        """Whether a parameter is annotated with a scalar type, which a tile argument is refused for."""
        if (
            param.annotation is None
            or fn in self.bodies
            or any(element_name(member) in generic_names(fn) for member in union_members(param.annotation))
        ):
            return False
        if self.container_union(self.module, param.annotation) is not None:
            return False
        return isinstance(self.module.resolve(param.annotation, self.types), Dtype)

    def method_transpose(self, base: Expr, node: ast.Call) -> Expr:
        """`x.transpose()` swaps the two axes of a matrix tile, whose swapped element is read directly."""
        if node.args or node.keywords:
            raise self.error(node, "`transpose()` takes no arguments; a tile has two axes")
        if not (isinstance(base.type, TileType) and len(base.type.shape) == 2):
            raise self.error(node, f"`transpose()` needs a rank-2 tile, got {base.type}")
        rows, cols = base.type.shape
        return Transpose(TileType(base.dtype, (cols, rows)), base, span=self.module.span(node))

    def local_function(self, node: ast.FunctionDef) -> FunctionVal:
        """The value of a local `def` or `lambda`, whose defaults are read at each call."""
        if node.decorator_list:
            raise self.error(node, "a decorator on a local `def` is not supported: call the helper directly")
        for default in (value for value in default_values(node) if value is not None):
            if not isinstance(self.binding(default), Const):
                raise self.error(
                    default,
                    f"the default `{ast.unparse(default)}` of a local `def` reads a runtime value; "
                    "defaults are read when the helper is called, so use a literal",
                )
        return FunctionVal(self.module, node, self.env)

    def visit_Lambda(self, node: ast.Lambda) -> Binding:
        """A `lambda` is a local helper whose body is one `return`."""
        return self.local_function(lambda_definition(node))

    def meant(self, value: Expr) -> Expr:
        """`value` without its conversions, and what a local that is assigned once holds."""
        match value:
            case Cast(operand=operand):
                return self.meant(operand)
            case Var(name=name) if name in self.meanings:
                return self.meant(self.meanings[name])
        return value

    def swapped(self, tile: Expr, node: ast.AST) -> Expr:
        """The transpose of a rank-2 tile, the operand an orientation of `Tile.ein` needs."""
        rows, cols = tile.shape
        return Transpose(TileType(tile.dtype, (cols, rows)), tile, span=self.module.span(node))

    def whole(self, value: Binding | None, node: ast.expr) -> Expr:
        """The value of `node`, bound to `value`; a tensor by itself is all of it, as `v` in `x[i, :] @ v`."""
        if not isinstance(value, TensorVal):
            return self.require_expr(value, node)
        return self.expr(all_of(node))

    def whole_count(self, count: Expr, node: ast.AST | Span) -> int | None:
        """A count made of constants and of lengths that the launch supplies, None for any other."""
        match self.meant(count):
            case Const(value=int(found)):
                return found
            case Dim(tensor=ref, axis=axis) if self.is_given(ref):
                return self.whole_extent(ref, axis, node)
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in BINARY:
                left, right = self.whole_count(lhs, node), self.whole_count(rhs, node)
                return None if left is None or right is None else int(BINARY[op](left, right))
            case Select(cond=cond, then=then, orelse=orelse):
                holds = self.whole_count(cond, node)
                return None if holds is None else self.whole_count(then if holds else orelse, node)
        return None

    def range_bounds(self, node: ast.Call) -> tuple[Expr, Expr, int]:
        if not 1 <= len(node.args) <= 3 or node.keywords:
            raise self.error(node, "`range` takes one to three positional integer arguments")
        values = [self.expr(a) for a in node.args]
        span = self.module.span(node)
        lo, hi = (Const(PY_INT, 0, span=span), values[0]) if len(values) == 1 else (values[0], values[1])
        step = values[2] if len(values) == 3 else Const(PY_INT, 1, span=span)
        if not isinstance(step, Const):
            raise self.needs_constant(node.args[2], step, "the step of a loop")
        if not isinstance(step.value, int):
            raise self.error(node, "the step of a loop must be an integer constant")
        if step.value == 0:
            raise self.error(node, "the step of a loop must not be zero")
        if isinstance(lo.type, TileType) or isinstance(hi.type, TileType):
            raise self.error(node, "a loop counts to one number, not to a tile: reduce the tile, or loop per element")
        dtype = self.arith.common(lo.dtype, hi.dtype)
        if dtype is None or not (dtype.is_int or dtype == PY_INT):
            raise self.error(node, f"loop bounds have types {lo.type} and {hi.type}; convert one side")
        return self.coerce(lo, dtype, node), self.coerce(hi, dtype, node), step.value
