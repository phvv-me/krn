from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum, auto
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Literal, Self

from .._internals.dataclass import node
from ..compiler.arithmetic_spec import ArithmeticSpec
from ..compiler.contract import Invariance, NumericContract, Reproducibility
from ..compiler.enums import Family
from ..compiler.resolve import OperationRequirement, resolve
from ..errors import TargetError
from ..facts.opacity import OpaqueBehavior
from ..facts.targets import Target
from ..frontend.memory import Matrix, Tensor, Vector
from ..runtime.api import Device, Stream
from ..types.numbers.floating import (
    FloatingPoint,
    bf16,
    f4e2m1,
    f6e2m3,
    f6e3m2,
    f8e3m4,
    f8e4m3fn,
    f8e4m3fnuz,
    f8e5m2,
    f8e5m2fnuz,
    f16,
    f32,
    f64,
    fp,
)

if TYPE_CHECKING:
    from ..la.sparse import N2M4, NM, Coo, Rows

NARROW = frozenset({f4e2m1, f6e2m3, f6e3m2})
EIGHT = frozenset({f8e5m2, f8e4m3fn, f8e4m3fnuz, f8e5m2fnuz, f8e3m4})
STACKED = (f16, bf16, f32, f64)


class Op(StrEnum):
    MATMUL = auto()
    SPMV = auto()
    SPMM = auto()


class Origin(StrEnum):
    VENDOR = auto()
    OURS = auto()
    HOST = auto()


class Epilogue(StrEnum):
    """Fused after the multiply. cuBLASLt has no SILU epilogue (nvmath 1.0 header): there only ours fuses it."""

    NONE = auto()
    BIAS = auto()
    RELU = auto()
    GELU = auto()
    BIAS_RELU = auto()
    BIAS_GELU = auto()
    SILU = auto()


class Compute(StrEnum):
    EXACT = auto()
    STRICT = auto()
    TF32 = auto()
    EMULATED = auto()

    @property
    def reduced(self) -> bool:
        """Whether the mode reduces input precision: an explicit call asks for it, and it warns once per call site."""
        return self in (Compute.TF32, Compute.EMULATED)


type Precision = Compute | Literal["exact", "strict", "tf32", "emulated"]
_EMULATED_WORKSPACE = 2 << 30


@dataclass(frozen=True, slots=True, kw_only=True)
class ProductOptions:
    """Plan-time options. The target fills the defaults; `numerics_key` is the part that changes results or
    algorithms."""

    workspace_bytes: int = 32 << 20
    sm_count: int = 0
    mantissa_bits: int = 0
    candidates: int = 8
    threads: int = 0

    def __post_init__(self) -> None:
        if self.mantissa_bits < 0:
            raise ValueError(f"mantissa_bits is a bit count, 0 for dynamic control, got {self.mantissa_bits}")

    @property
    def numerics_key(self) -> tuple[int, int, int]:
        return (self.workspace_bytes, self.sm_count, self.mantissa_bits)

    @classmethod
    def of(cls, target: Target, precision: Compute = Compute.EXACT) -> Self:
        if precision is Compute.EMULATED:
            return cls(workspace_bytes=_EMULATED_WORKSPACE)
        return cls(workspace_bytes=target.library_workspace_bytes)


@node
class OperationOperands(ABC):
    """The operands of one operation: its inputs and the `out` it writes."""

    @property
    @abstractmethod
    def out(self) -> Tensor: ...

    def private(self, device: Device) -> Self:
        """Share inputs with the caller, but isolate writes made by the measuring thread."""
        return replace(self, out=device._empty(self.out.dtype, *self.out.shape))


@node
class Operands[A: fp, B: fp = A, Y: fp = A](OperationOperands):
    """The tensors of a multiply by role: `a` (m, k), `b` (k, n), the result `out` (m, n), the optional `bias` (n),
    which has the type of the result. `Operands[S]` is the uniform case."""

    a: Matrix[A]
    b: Matrix[B]
    out: Matrix[Y] = field()
    bias: Vector[Y] | None = None


@node
class SpmvOperands[A: fp, X: fp, Y: fp](OperationOperands):
    """`out = matrix @ x`: a sparse matrix (rows, columns) times a dense vector (columns) into a vector (rows)."""

    matrix: Rows[A] | Coo[A]
    x: Vector[X]
    out: Vector[Y] = field()


@node
class RowOperands(OperationOperands):
    a: Rows
    b: Rows
    out: Matrix = field()


@node
class SpmmOperands[A: fp, X: fp, Y: fp](OperationOperands):
    """`out = matrix @ x`: a sparse matrix (rows, columns) times a dense matrix (columns, n) into a matrix (rows, n)."""

    matrix: Rows[A] | Coo[A] | NM[A, N2M4]
    x: Matrix[X]
    out: Matrix[Y] = field()


@node
class Problem:
    """shape is (m, n, k) for a multiply, (rows, columns, stored entries[, n]) for a sparse one, whose `layout` names
    the format (`Csr`, `Ell`, `Bsr`, `Coo`)."""

    op: Op
    dtypes: tuple[type[FloatingPoint], ...]
    shape: tuple[int, ...]
    options: ProductOptions
    epilogue: Epilogue = Epilogue.NONE
    batch: int = 1
    layout: str = ""
    precision: Compute = Compute.EXACT
    requirement: OperationRequirement | None = None
    block: int = 0
    longest: int = 0
    common_rows: int = 1
    rhs_words: str = ""
    rhs_vectors: bool = False
    unit_tiles: bool = False
    tile_side: int = 0
    compute_units: int = 0

    @property
    def bucket(self) -> tuple[int, ...]:
        """Powers of two, but dims up to 64 stay exact: decode-sized rows select other kernels."""
        return tuple(d if d <= 64 else 1 << (d - 1).bit_length() for d in self.shape)

    @property
    def arithmetic(self) -> ArithmeticSpec | None:
        """The arithmetic the caller explicitly requested, which the chosen route must confirm."""
        return self.requirement.arithmetic if self.requirement else None

    @property
    def contract(self) -> NumericContract:
        """The contract the requirement realizes on its own; the dispatcher resolves it against the scope first."""
        return resolve(NumericContract(), self.requirement).contract

    @property
    def numerics_key(self) -> tuple[str, int, int, int, ArithmeticSpec | None]:
        """The contract, the plan-changing options and the arithmetic request: two problems that differ in any of them
        never share a plan."""
        return (self.contract.key, *self.options.numerics_key, self.arithmetic)


class Candidate[O: OperationOperands](ABC):
    """One implementation of one operation: who it is and what it refuses. The class of its operation adds `run`, which
    only enqueues and never synchronizes."""

    name: ClassVar[str]
    op: ClassVar[Op]
    origin: ClassVar[Origin]
    version: ClassVar[str] = ""
    precisions: ClassVar[frozenset[Compute]] = frozenset({Compute.EXACT, Compute.STRICT})
    guarantees: ClassVar[frozenset[Reproducibility]] = frozenset({Reproducibility.NATIVE})
    invariances: ClassVar[Invariance] = Invariance(0)

    def implementation(self, problem: Problem, target: Target) -> str:
        """Name the implementation selected from the declaration alone."""
        return self.name

    def parameters(self, problem: Problem, target: Target) -> tuple[tuple[str, str | int], ...]:
        """Launch choices that can be derived without reading any tensor."""
        return ()

    def algorithm(self, problem: Problem, operands: O) -> str:
        """The algorithm this route runs for these operands, as a benchmark record names it: its name, unless the
        vendor library reports the algorithm it chose on its own."""
        return self.name

    def unavailable(self, target: Target) -> str | None:
        """Why this implementation cannot run on the machine at all, or None if available."""
        return None

    def capturable(self, problem: Problem, operands: O | None) -> bool:
        """Whether `run` may enqueue these operands while a graph is being captured, which allows no planning of
        its own: a vendor adapter answers whether it has planned them already. Without operands, whether it ever can."""
        return True

    def library_version(self) -> str:
        return self.version

    def effective(self, problem: Problem, environ: Mapping[str, str]) -> ArithmeticSpec:
        """The arithmetic this route runs the problem with, under the environment variables that change it. A route
        that does not report one states nothing, so every field of an explicit request is refused as unverifiable."""
        return ArithmeticSpec(family=Family.DOT if problem.op is Op.SPMV else Family.MATRIX)

    def opaque(self, problem: Problem, target: Target) -> OpaqueBehavior | None:
        """The vendor compute this route runs inside one instruction, whose internal arithmetic the call cannot inspect,
        or None when the route's arithmetic is its own."""
        return None

    def contract_refusal(self, contract: NumericContract) -> str | None:
        """Why the bits of this candidate do not meet the requested contract, or None if they do."""
        if contract.reproducibility not in self.guarantees:
            kinds = ", ".join(sorted(self.guarantees))
            return f"{self.name} guarantees {kinds}, not reproducibility={contract.reproducibility}"
        if missing := contract.invariance & ~self.invariances:
            flags = "|".join(name.lower() for name, flag in Invariance.__members__.items() if flag in missing)
            return f"{self.name} is not invariant under {flags}"
        return None

    @abstractmethod
    def refusal(self, problem: Problem, target: Target) -> str | None:
        """Why this candidate cannot run the problem (dtype, layout, epilogue, architecture), or None if it can."""

    @abstractmethod
    def run(self, problem: Problem, operands: O, stream: Stream) -> None: ...


class MatmulCandidate(Candidate[Operands]):
    @abstractmethod
    def run(self, problem: Problem, operands: Operands, stream: Stream) -> None: ...


class SpmvCandidate(Candidate[SpmvOperands]):
    @abstractmethod
    def run(self, problem: Problem, operands: SpmvOperands, stream: Stream) -> None: ...


class RowCandidate(Candidate[RowOperands]):
    """Multiply two row iterators directly, including a dense left view."""


class SpmmCandidate(Candidate[SpmmOperands]):
    def prepare(self, problem: Problem, operands: SpmmOperands, stream: Stream) -> Callable[[], None]:
        """Bind fixed operands for a library route without a separate preparation API."""
        return partial(self.run, problem, operands, stream)

    @abstractmethod
    def run(self, problem: Problem, operands: SpmmOperands, stream: Stream) -> None: ...


class NoCandidate(LookupError):
    """Every candidate refused. The message lists each refusal, so the fix (install a wheel, relax a flag) is in it."""


class LibraryTargetError(TargetError, NoCandidate):
    """An explicit library choice cannot run on this target."""


class Declined(RuntimeError):
    """Raised by `Candidate.run` before it enqueues anything when planning shows that it cannot take the problem after
    all (a vendor library answers NOT_SUPPORTED)."""


class LayoutDeclined(Declined):
    """A decline for the layout of this call's operands only, which the problem does not key: the same problem
    with its operands laid out otherwise may plan, so the dispatcher forgets it once the call is answered."""
