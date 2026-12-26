import ast
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from types import FunctionType
from typing import TypedDict

from ..._internals.dataclass import node
from ...errors import Span
from ...exceptions.sites import ArgTag
from ...facts.targets import Target
from ..callback import Callback
from ..dtypes import Arithmetic, Dtype, Sketch
from ..ir import Access, Expr, ParamType, Stmt, TensorRef
from ..source import Location, Module, StructDef
from ..syntax import located

type Number = int | float


type ConstValue = Sketch


type ConstValues = Mapping[str, Mapping[str, ConstValue]]


type Payload = tuple[ArgTag, tuple[Expr, ...]]


type Specialized = tuple[Span, tuple[Dtype, ...], type | None, tuple[tuple[str, ParamType], ...]]


@dataclass(eq=False, slots=True)
class TensorVal:
    """A tensor, or a view of one that holds each axis in `fixed` at one place, as the row `x[i]` does."""

    ref: TensorRef
    fixed: Mapping[int, Expr] = dataclass_field(default_factory=dict)

    @property
    def free(self) -> tuple[int, ...]:
        """The axes of the tensor that the view leaves."""
        return tuple(axis for axis in range(self.ref.type.rank) if axis not in self.fixed)


@dataclass(eq=False, slots=True)
class StructVal:
    definition: StructDef
    fields: dict[str, Binding]
    types: dict[str, Dtype]


def lambda_definition(node: ast.Lambda) -> ast.FunctionDef:
    """A `lambda` as a local `def` whose body is one `return`."""
    body = located(ast.Return(value=node.body), node.body)
    return located(
        ast.FunctionDef(name="lambda", args=node.args, body=[body], decorator_list=[], returns=None, type_params=[]),
        node,
    )


@dataclass(frozen=True, kw_only=True)
class BoundScalar:
    """A number that a partial binds to a kernel argument, a constant of the body as a call would pass.

    Its dtype is that of a typed scalar, or a Python kind (PY_BOOL, PY_INT or PY_FLOAT)."""

    value: Number
    dtype: Dtype


@dataclass(frozen=True, kw_only=True)
class BoundTensor:
    """A tensor a partial binds to a kernel argument: an operand of the launch, `name` in the entry."""

    name: str


type BoundArgument = BoundScalar | BoundTensor | Callee


@dataclass(frozen=True, kw_only=True)
class Callee:
    """A kernel passed as the argument `param`: the `@kernel` definition at `path` under `name`.

    `args` and `keywords` hold what a partial binds to it, None for a placeholder. Its identity is this value."""

    param: str
    path: Path
    name: str
    args: tuple[BoundArgument | None, ...] = ()
    keywords: tuple[tuple[str, BoundArgument], ...] = ()
    source: Callback | None = None

    def operands(self) -> tuple[str, ...]:
        """The names of the tensor operands the partial binds, in parameter order."""
        bound = (*self.args, *(value for _, value in self.keywords))
        names = []
        for argument in bound:
            if isinstance(argument, BoundTensor):
                names.append(argument.name)
            elif isinstance(argument, Callee):
                names.extend(argument.operands())
        return tuple(names)


@node
class FunctionVal:
    """A function as a value; a local one keeps its scope, whose names are late-bound as in Python."""

    module: Module
    definition: ast.FunctionDef
    enclosing: Mapping[str, Binding] | None = dataclass_field(default=None, compare=False)
    args: tuple[Binding | None, ...] = ()
    keywords: tuple[tuple[str, Binding], ...] = ()
    binding_path: str = ""

    def callee(self, name: str) -> FunctionVal | None:
        """The device function that `name` calls here, a `def` or `lambda` of this body or a scope around it."""
        for statement in self.definition.body:
            if isinstance(statement, ast.FunctionDef) and statement.name == name:
                return FunctionVal(self.module, statement, self.enclosing)
            if (
                isinstance(statement, ast.Assign)
                and isinstance(statement.value, ast.Lambda)
                and any(isinstance(target, ast.Name) and target.id == name for target in statement.targets)
            ):
                return FunctionVal(self.module, lambda_definition(statement.value), self.enclosing)
        if isinstance(bound := (self.enclosing or {}).get(name), FunctionVal):
            return bound
        if (found := self.module.lookup(name)) and isinstance(found[1], ast.FunctionDef):
            return FunctionVal(found[0], found[1])
        return None


class OperationVal:
    """A `krn.math` function held by a name or a parameter, which specializes a helper that takes it."""

    def __init__(self, operation: FunctionType) -> None:
        self.operation = operation


@node
class CallSpan(Span):
    """The original source position plus the inline expansion that reached it."""

    callers: tuple[Span, ...]


@node
class TypeVal:
    """A number type known at capture: `T.f16`, a resolved selector, `a.dtype`, a `type[F]` field."""

    dtype: Dtype


@node
class Packed:
    """Several values from one call, for unpacking: `rows, cols = block.tile(bm, bn)`."""

    items: tuple[Expr, ...]


@node
class Seq:
    """A list or tuple of a fixed length, each item a constant or a register that holds a snapshot."""

    items: tuple[Binding, ...]
    name: str


@node
class Auto:
    """`AUTO`: the compiler chooses, which on a target without the mechanism means nothing."""


AUTO_VALUE = Auto()


@node
class Absent:
    """`None` where an optional operand is, which only `is None` and `is not None` read, and both fold."""


ABSENT = Absent()


@node
class VersionVal:
    """The version of a `krn.math` function that a string or a `T.Method` argument of the kernel names."""

    name: str


@dataclass(slots=True)
class Weak:
    """A local whose every value so far is a bare literal, which takes the first typed value's type."""

    sites: list[tuple[list[Stmt], int]]
    read: bool = False


@dataclass(slots=True)
class SequenceScope:
    """Track register names in one Python frame, including suspended generator consumers."""

    active: list[tuple[str, dict[str, Binding]]] = dataclass_field(default_factory=list)
    ended: dict[str, tuple[str, tuple[str, ...]]] = dataclass_field(default_factory=dict)


@node
class Consumer:
    """The `for` loop over an inlined generator: the scope its body runs in, and what it binds and does."""

    env: dict[str, Binding]
    module: Module
    types: dict[str, Dtype]
    target: ast.expr
    body: list[ast.stmt]
    outer: Consumer | None
    frames: tuple[ast.FunctionDef, ...]
    unbound: dict[str, str]
    sequences: SequenceScope


type Held = TensorVal | StructVal | FunctionVal | OperationVal | TypeVal | Packed | Auto | Absent | Seq | VersionVal


type Binding = Expr | Held


WHAT: dict[type, str] = {
    TensorVal: "a tensor",
    StructVal: "a struct",
    TypeVal: "a type",
    Packed: "several values",
    Auto: "AUTO",
    Absent: "None",
    Seq: "a sequence",
    VersionVal: "the name of a version",
    FunctionVal: "a device function",
    OperationVal: "a krn.math function",
}


@node
class IntrinsicSpec:
    dtype: Dtype | None
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    types: tuple[Dtype, ...] = ()
    default_width: int = 0

    @property
    def mask(self) -> int | None:
        return self.parameters.index("mask") if "mask" in self.parameters else None

    @property
    def parameters(self) -> tuple[str, ...]:
        return (*self.required, *self.optional)


@node
class Reach:
    """A use of a name a function does not bind: a `field`, a load, its shape, or the object `whole`."""

    name: str
    field: str | None
    access: Access
    whole: bool


class Inputs(TypedDict, total=False):
    """What a capture takes besides the kernel, by the name of each parameter that it is for.

    absent: the parameters the call passed None for, which take no slot of the compiled kernel. filled: the entries the
    call keyed at 1 or more (`Guarded`), whose divisions need no check of their divisor. methods: the version of
    `krn.math`'s functions that each `T.Method` parameter was given. site: the file and the line a specialization body
    starts at, since the bodies of one kernel are all named `_`."""

    absent: frozenset[str]
    arithmetic: Arithmetic
    callees: Mapping[str, Callee] | None
    classes: Mapping[str, type[BaseException]] | None
    consts: ConstValues | None
    dtypes: Mapping[str, Dtype | Sketch] | None
    filled: frozenset[str]
    methods: Mapping[str, str] | None
    numbers: Mapping[str, Dtype] | None
    operations: Mapping[str, FunctionType] | None
    ranks: Mapping[str, int] | None
    site: Location | None
    structs: Mapping[str, str] | None
    target: Target | None
    type_arguments: Mapping[str, Dtype | Sketch] | None
    values: Mapping[str, Number] | None


type Lowered = tuple[Module, ast.FunctionDef, list[Binding | None]] | Binding
