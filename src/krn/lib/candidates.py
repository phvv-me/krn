"""The candidate vocabulary of the library dispatch: the operations, modes, problems and candidate classes that `lib`
weighs and that each vendor adapter subclasses. It imports nothing from the dispatch, so adapters can import it."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum, auto
from typing import TYPE_CHECKING, ClassVar, Literal, Self

from .._internals.dataclass import node
from ..cache.tuning import TuningDb as TuningDb
from ..compiler.arithmetic_spec import ArithmeticSpec, Family
from ..compiler.contract import Invariance, NumericContract, Reproducibility
from ..compiler.resolve import OperationRequirement, resolve
from ..errors import TargetError
from ..facts.opacity import OpaqueBehavior
from ..facts.targets import Target
from ..frontend.memory import Matrix, Tensor, Vector
from ..runtime.api import Device, Stream
from ..types.numbers.floating import FloatingPoint, fp

if TYPE_CHECKING:
    from ..la.sparse import N2M4, NM, Coo, Rows


class Op(StrEnum):
    MATMUL = auto()
    CHOLESKY = auto()
    SOLVE_TRIANGULAR = auto()
    FFT = auto()
    SPMV = auto()
    SPMM = auto()


class Mode(StrEnum):
    """The library filter. VENDOR and OURS filter the candidates by origin, AUTO leaves it to the policy."""

    AUTO = auto()
    VENDOR = auto()
    OURS = auto()
    CUBLASLT = auto()
    CUBLAS = auto()
    CUSPARSE = auto()
    HIPBLASLT = auto()
    MPS = auto()
    MKL = auto()
    ONEDNN = auto()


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
    EXACT = auto()  # each routine's own omitted-control arithmetic, the default; nothing is reduced by the request
    STRICT = auto()  # full input precision and the accumulator the dtypes name (pedantic f32 on cuBLASLt)
    TF32 = auto()  # cuBLAS 32F_FAST_TF32 and oneDNN fpmath tf32; MPSMatrixMultiplication has no such mode
    EMULATED = auto()  # cuBLAS BF16x9 (fp32) and fixed-point (fp64), Ozaki schemes

    @property
    def reduced(self) -> bool:
        """Whether the mode reduces input precision: an explicit call asks for it, and it warns once per call site."""
        return self in (Compute.TF32, Compute.EMULATED)


type Precision = Compute | Literal["exact", "strict", "tf32", "emulated"]
_EMULATED_WORKSPACE = 2 << 30  # cuBLAS fixed-point emulation takes about 1 GB at 4096^3 and never more than 8 GB


@dataclass(frozen=True, slots=True, kw_only=True)
class LibOptions:
    """Plan-time options. The target fills the defaults; `numerics_key` is the part that changes results or algorithms.

    workspace_bytes: cuBLASLt maximum workspace for the heuristic; hipBLASLt defaults to 0, so it must be set.
    sm_count: carve the multiply to this many SMs or CUs (nvmath `sm_count_target`), 0 for all.
    mantissa_bits: the FP64 emulation's fixed mantissa bit count (cuBLAS fixed mantissa control), 0 for the library's
    dynamic control, which keeps FP64 accuracy and runs native FP64 where the emulation would not.
    candidates: heuristic results kept for autotuning, not keyed.
    threads: CPU threads, 0 for all cores; keyed for tuning only.
    """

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
    """The operands of one operation: its inputs and the `out` it writes.

    A subclass declares `out = field()`, which replaces the abstract property when the class is created (the dataclass
    then removes the assignment, so the field has no default and keeps its place in the positional order).
    """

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
    options: LibOptions
    epilogue: Epilogue = Epilogue.NONE
    batch: int = 1
    layout: str = ""
    precision: Compute = Compute.EXACT
    requirement: OperationRequirement | None = None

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
    """One implementation of one operation: who it is and what it refuses. The class of its operation adds `run`,
    which only enqueues and never synchronizes. Machine-wide inability to run belongs in `unavailable`, while
    `refusal` describes unsupported problems."""

    name: ClassVar[str]
    op: ClassVar[Op]
    origin: ClassVar[Origin]
    version: ClassVar[str] = ""  # fallback for adapters without a runtime library version query
    precisions: ClassVar[frozenset[Compute]] = frozenset({Compute.EXACT, Compute.STRICT})  # the modes it runs as-is
    guarantees: ClassVar[frozenset[Reproducibility]] = frozenset({Reproducibility.NATIVE})  # the requests its bits meet
    invariances: ClassVar[Invariance] = Invariance(0)  # the changes its bits stay equal under
    contender: ClassVar[bool] = False  # a variant that only the tuner and a stored winner pick, never the static order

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

    def stream_refusal(self, problem: Problem, streams: int, environ: Mapping[str, str]) -> str | None:
        """Why a launch that shares `streams` streams cannot keep the bits its contract asks for, or None if it can."""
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


class SpmmCandidate(Candidate[SpmmOperands]):
    @abstractmethod
    def run(self, problem: Problem, operands: SpmmOperands, stream: Stream) -> None: ...


class NoCandidate(LookupError):
    """Every candidate refused. The message lists each refusal, so the fix (install a wheel, relax a flag) is in it."""


class LibraryTargetError(TargetError, NoCandidate):
    """An explicit library choice cannot run on this target."""


class Declined(RuntimeError):
    """Raised by `Candidate.run` before it enqueues anything when planning shows that it cannot take the problem after
    all (a vendor library answers NOT_SUPPORTED). The call falls to the next candidate, and the reason joins the list
    that `NoCandidate` prints."""


class LayoutDeclined(Declined):
    """A decline for the layout of this call's operands only, which the problem does not key: the same problem
    with its operands laid out otherwise may plan, so the dispatcher forgets it once the call is answered."""


class Planned(MatmulCandidate):
    """A matmul candidate whose library the machine lists while its adapter is planned and not built: it refuses every
    problem by name and enqueues nothing, so the dispatch says why the library is not used."""

    op = Op.MATMUL
    origin = Origin.VENDOR
    library: ClassVar[str]  # the library the machine lists, as the loader names it

    def unavailable(self, target: Target) -> str | None:
        return (
            f"the {self.name} adapter for {self.library} is planned and not built yet, so it cannot run on "
            f"{target.arch}; use lib.mode=auto or ours until it lands"
        )

    def refusal(self, problem: Problem, target: Target) -> str | None:
        return self.unavailable(target)

    def run[S: fp](self, problem: Problem, operands: Operands[S], stream: Stream) -> None:
        raise Declined(f"the {self.name} adapter is planned and not built, so it enqueues nothing")


class Hipblaslt(Planned):
    name, library = "hipblaslt", "hipblaslt"


class Mkl(Planned):
    name, library = "mkl", "mkl_rt"


class Onednn(Planned):
    name, library = "onednn", "dnnl"


PLANNED: tuple[Planned, ...] = (Hipblaslt(), Mkl(), Onednn())  # refuse by name where their library is listed
