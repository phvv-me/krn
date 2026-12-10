import ctypes
import threading
import weakref
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from enum import IntEnum, IntFlag, auto
from functools import cache, cached_property
from importlib import import_module
from types import ModuleType

from ..._internals.budget import BoundedMap
from ..._internals.cuda import libraries
from ..._internals.dataclass import node
from ...compiler.arithmetic_spec import CONTRACTION, ArithmeticSpec, Family, Format
from ...compiler.contract import ReductionOrder, Reproducibility
from ...facts.opacity import OpaqueBehavior, opaque_for
from ...facts.targets import NV, Target
from ...frontend.memory import Vector
from ...lib.candidates import (
    Compute,
    Declined,
    Epilogue,
    LayoutDeclined,
    LibOptions,
    MatmulCandidate,
    Op,
    Operands,
    Origin,
    Problem,
)
from ...runtime.api import Stream
from ...types.numbers.floating import (
    FloatingPoint,
    bf16,
    f8e4m3fn,
    f8e4m3fnuz,
    f8e5m2,
    f8e5m2fnuz,
    f16,
    f32,
    f64,
    name_of,
)
from ...types.numbers.integer import u8
from . import cublas

type Pointers = tuple[int, int, int, int | None]
type Stored = tuple[bool, bool]
_SCALARS: dict[tuple[type[FloatingPoint], ...], type[ctypes.c_float | ctypes.c_double]] = {
    (f16, f16, f16): ctypes.c_float,
    (bf16, bf16, bf16): ctypes.c_float,
    (f16, f16, f32): ctypes.c_float,
    (bf16, bf16, f32): ctypes.c_float,
    (f32, f32, f32): ctypes.c_float,
    (f64, f64, f64): ctypes.c_double,
}
_HALF_INPUTS = ((f16, f16, f16), (bf16, bf16, bf16), (f16, f16, f32), (bf16, bf16, f32))
_FP8 = {f8e4m3fn, f8e4m3fnuz, f8e5m2, f8e5m2fnuz}
_FNUZ = {f8e4m3fnuz, f8e5m2fnuz}
FP8_SM = 89
TN = (False, True)
ROUTINE_MAP: dict[tuple[Compute, tuple[type[FloatingPoint], ...]], str] = {
    **{(precision, triple): "COMPUTE_32F" for precision in (Compute.EXACT, Compute.STRICT) for triple in _HALF_INPUTS},
    **{
        (Compute.EXACT, (a, b, out)): "COMPUTE_32F"
        for a in _FP8
        for b in _FP8
        if (a, b) != (f8e5m2, f8e5m2)
        for out in (f16, bf16, f32)
    },
    (Compute.EXACT, (f32, f32, f32)): "COMPUTE_32F",
    (Compute.STRICT, (f32, f32, f32)): "COMPUTE_32F_PEDANTIC",
    (Compute.EXACT, (f64, f64, f64)): "COMPUTE_64F",
    (Compute.STRICT, (f64, f64, f64)): "COMPUTE_64F",
    (Compute.TF32, (f32, f32, f32)): "COMPUTE_32F_FAST_TF32",
    (Compute.EMULATED, (f32, f32, f32)): "COMPUTE_32F_EMULATED_16BFX9",
    (Compute.EMULATED, (f64, f64, f64)): "COMPUTE_64F_EMULATED_FIXEDPOINT",
}
_EPILOGUES = {
    Epilogue.NONE: "DEFAULT",
    Epilogue.BIAS: "BIAS",
    Epilogue.RELU: "RELU",
    Epilogue.GELU: "GELU",
    Epilogue.BIAS_RELU: "RELU_BIAS",
    Epilogue.BIAS_GELU: "GELU_BIAS",
}
_TF32_OVERRIDE, _STRATEGY, _WORKSPACE = "NVIDIA_TF32_OVERRIDE", "CUBLAS_EMULATION_STRATEGY", "CUBLAS_WORKSPACE_CONFIG"
_ENVIRONMENT = (_TF32_OVERRIDE, _STRATEGY, _WORKSPACE)
_ACCUMULATE: Mapping[str, Format] = {
    "COMPUTE_32F": Format.F32,
    "COMPUTE_32F_PEDANTIC": Format.F32,
    "COMPUTE_32F_FAST_TF32": Format.F32,
    "COMPUTE_64F": Format.F64,
}
_OPAQUE_OPERATIONS: Mapping[str, str] = {
    "COMPUTE_32F_FAST_TF32": "accumulate.tf32",
    "COMPUTE_32F_EMULATED_16BFX9": "accumulate.bf16x9",
}
"""The `facts.opacity` operation of each reduced compute; FP8 fast accumulation is `accumulate.fp8.fast`."""


class Scheme(IntFlag):
    """cublasLtReductionScheme_t, the bits of the REDUCTION_SCHEME_MASK preference (cuBLAS 13.5, section 3.3.27).
    INPLACE and OUTPUT_TYPE keep partial sums in the output type, COMPUTE_TYPE in the compute type."""

    NONE = 0
    INPLACE = auto()
    COMPUTE_TYPE = auto()
    OUTPUT_TYPE = auto()
    ALL = INPLACE | COMPUTE_TYPE | OUTPUT_TYPE


class Units(IntFlag):
    """cublasLtNumericalImplFlags_t, the bits of the IMPL_MASK preference: the unit an algorithm multiplies with is
    bits 0 to 7, its accumulator and input types the bits above."""

    FMA = auto()
    TENSOR = 0xFE  # every matrix unit, HMMA, IMMA and DMMA among them
    ALL = 2**64 - 1

    @classmethod
    def allowed(cls, problem: Problem) -> Units:
        """The units the heuristic may pick for `problem`.

        A half product with a vector side keeps to FMA: the tensor cores round their float32 accumulator toward zero,
        which over k / 16 steps costs a matrix-vector product on sm_90 two orders of magnitude of accuracy
        (roadmap/upstream/nv-cublaslt-half-matvec-hopper)."""
        m, n, _ = problem.shape
        if 1 in (m, n) and all(dtype in _NARROW for dtype in problem.dtypes[:2]):
            return cls.ALL & ~cls.TENSOR
        return cls.ALL


_OUTPUT_TYPED = Scheme.INPLACE | Scheme.OUTPUT_TYPE
_NARROW = (f16, bf16)
_BIASED = frozenset({Epilogue.BIAS, Epilogue.BIAS_RELU, Epilogue.BIAS_GELU})
_FAST_ACCUM_SM = frozenset({89, 90})


def compute_type(precision: Compute, dtypes: tuple[type[FloatingPoint], ...]) -> str:
    """The compute type a request runs with on cuBLASLt. A pair that `ROUTINE_MAP` does not name is declined with the
    documented triples, never given a guessed type."""
    try:
        return ROUTINE_MAP[precision, dtypes]
    except KeyError:
        documented = ", ".join(_names(triple) for triple in _SCALARS)
        raise Declined(
            f"cuBLASLt compute {precision} is not documented for {_names(dtypes)}; cuBLASLt documents (A, B, D) = "
            f"{documented} only"
        ) from None


def effective_arithmetic(problem: Problem, environ: Mapping[str, str]) -> ArithmeticSpec:
    """The arithmetic cuBLASLt runs `problem` with under `environ`. A variable is listed when set."""
    compute = compute_type(problem.precision, problem.dtypes)
    compute_format = None if _STRATEGY in environ else _ACCUMULATE.get(compute)
    output = Format(name_of(problem.dtypes[2]))
    fast = _fast_accumulation(problem)
    return ArithmeticSpec(
        family=Family.MATRIX,
        product_input=_product_input(problem, environ),
        # An FP8 product sums inside the matrix unit at the precision the target keeps there, which the compute type
        # does not set: on Hopper about 13 bits between promotions, FAST_ACCUM or not (GH200, 2026-12-04).
        accumulate=None if _is_fp8(problem) else compute_format,
        partial_storage=_partial_storage(reduction_schemes(problem), compute_format, output),
        fast_accumulation=fast,
        contraction=CONTRACTION["matrix unit"],
        reduction_order=ReductionOrder.ROUTINE,
        output=output,
        algorithm=_routine(problem, compute),
        workspace_bytes=problem.options.workspace_bytes,
        environment=tuple((name, environ[name]) for name in _ENVIRONMENT if name in environ),
    )


class MantissaControl(IntEnum):
    """cudaEmulationMantissaControl_t (library_types.h, cuBLAS 13.10): DYNAMIC takes the bits the operands need, and
    FIXED takes the count the descriptor names."""

    DYNAMIC = 0
    FIXED = auto()


def _fp64_emulated(problem: Problem) -> bool:
    """Whether the multiply is float64 under EMULATED: the fixed-point scheme this route configures."""
    return problem.precision is Compute.EMULATED and problem.dtypes == (f64, f64, f64)


def _routine(problem: Problem, compute: str) -> str:
    """The routine a record names: its compute type, and for FP64 emulation the strategy and mantissa control."""
    if not _fp64_emulated(problem):
        return compute
    mantissa = f"fixed {problem.options.mantissa_bits}" if problem.options.mantissa_bits else "dynamic"
    return f"{compute}, strategy eager, mantissa {mantissa}, cuBLASLt {version()}"


def _emulation(api: ModuleType, cleanup: ExitStack, mantissa_bits: int) -> int:
    """A cublasLtEmulationDesc_t for one FP64 multiply: EAGER, so emulation runs wherever cuBLAS can run it, with the
    mantissa control the options name. The caller's cleanup frees it after the matmul descriptor that holds it."""
    strategy = _cublas().EmulationStrategy.EAGER
    handle = api.emulation_desc_create()
    cleanup.callback(api.emulation_desc_destroy, handle)
    control = MantissaControl.FIXED if mantissa_bits else MantissaControl.DYNAMIC
    settings: dict[int, int] = {
        api.EmulationDescAttribute.STRATEGY: strategy,
        api.EmulationDescAttribute.FIXEDPOINT_MANTISSA_CONTROL: control,
    }
    if mantissa_bits:
        settings[api.EmulationDescAttribute.FIXEDPOINT_MAX_MANTISSA_BIT_COUNT] = mantissa_bits
    for attribute, value in settings.items():
        cell = ctypes.c_int32(value)
        api.emulation_desc_set_attribute(handle, attribute, ctypes.addressof(cell), ctypes.sizeof(cell))
    return handle


def reduction_schemes(problem: Problem) -> Scheme:
    """The reduction schemes the heuristic may pick. REPEATABLE allows none, since a split reduction changes the
    bits."""
    if problem.contract.reproducibility is Reproducibility.REPEATABLE:
        return Scheme.NONE
    if problem.arithmetic and problem.arithmetic.partial_storage is Format.F32 and problem.dtypes[2] in _NARROW:
        return Scheme.COMPUTE_TYPE
    return Scheme.ALL


def _partial_storage(schemes: Scheme, compute_format: Format | None, output: Format) -> Format | None:
    """The one format every partial sum the allowed schemes store takes, else None. Without a split reduction there are
    no partial sums, so no format is stated."""
    formats: set[Format | None] = set()
    if schemes & Scheme.COMPUTE_TYPE:
        formats.add(compute_format)
    if schemes & _OUTPUT_TYPED:
        formats.add(output)
    return formats.pop() if len(formats) == 1 else None


def _fast_accumulation(problem: Problem) -> bool:
    """Whether FP8 fast accumulation runs: the descriptor flag is the documented FP8 mode, so a request for it on any
    other product is not confirmed."""
    asked = bool(problem.arithmetic and problem.arithmetic.fast_accumulation)
    return asked and _is_fp8(problem)


def _is_fp8(problem: Problem) -> bool:
    """Whether the product multiplies FP8 operands, which cuBLASLt takes only in pairs."""
    return all(dtype in _FP8 for dtype in problem.dtypes[:2])


def _bias_type(problem: Problem) -> type[FloatingPoint]:
    """The type cuBLASLt reads the bias of this product as: the result's type, except that an FP8 product with an f32
    result takes bf16."""
    if problem.dtypes[2] is f32 and _is_fp8(problem):
        return bf16
    return problem.dtypes[2]


def _product_input(problem: Problem, environ: Mapping[str, str]) -> Format | None:
    if problem.precision is Compute.EMULATED:
        return None
    if problem.precision is not Compute.TF32:
        return Format(name_of(problem.dtypes[0]))
    match environ.get(_TF32_OVERRIDE):
        case None:
            return Format.TF32
        case "0":
            return Format.F32
        case _:
            return None


def bindings() -> ModuleType:
    if (found := _binding("nvmath.bindings.cublasLt")) is None:
        raise ImportError("nvmath-python[cu13] is unavailable")
    return found


def _cublas() -> ModuleType:
    if (found := cublas.library()) is None:
        raise ImportError("nvmath-python[cu13] is unavailable")
    return found


@cache
def _binding(module: str) -> ModuleType | None:
    """The binding module `module`, imported on first use so that importing krn loads no CUDA package."""
    try:
        return import_module(module)
    except ImportError, OSError:
        return None


def version() -> int:
    api = bindings()
    try:
        return api.get_version()
    except api.cuBLASLtError as error:
        raise RuntimeError(str(error)) from error


def _names(dtypes: tuple[type[FloatingPoint], ...]) -> str:
    return f"({', '.join(name_of(dtype) for dtype in dtypes)})"


def _refusal(problem: Problem) -> str | None:
    if any(dtype in _FNUZ for dtype in problem.dtypes):
        return f"cuBLASLt multiplies the OCP FP8 formats e4m3 and e5m2, not the FNUZ ones of {_names(problem.dtypes)}"
    if any(dtype in _FP8 for dtype in problem.dtypes):
        if problem.dtypes[:2] == (f8e5m2, f8e5m2):
            return (
                "cuBLASLt has no FP8 product of two e5m2 operands: it multiplies e4m3 with e4m3 or e5m2, "
                "and e5m2 with e4m3"
            )
        if (problem.precision, problem.dtypes) not in ROUTINE_MAP:
            return f"cuBLASLt FP8 takes two FP8 operands and an f16, bf16 or f32 result, got {_names(problem.dtypes)}"
        if problem.epilogue in _BIASED and _bias_type(problem) is not problem.dtypes[2]:
            return (
                f"cuBLASLt reads the bias of an FP8 product with an {name_of(problem.dtypes[2])} result as "
                f"{name_of(_bias_type(problem))}, but a bias is held at the result's type here; a biased epilogue "
                "needs an f16 or bf16 result, so drop the bias or take one of those"
            )
        return None
    if problem.dtypes not in _SCALARS:
        documented = ", ".join(_names(triple) for triple in _SCALARS)
        return f"cuBLASLt documents (A, B, D) = {documented} only; got {_names(problem.dtypes)}"
    if problem.epilogue not in _EPILOGUES:
        return f"{problem.epilogue} has no cuBLASLt epilogue"
    if (problem.precision, problem.dtypes) not in ROUTINE_MAP:
        return f"cuBLASLt compute {problem.precision} is not documented for {_names(problem.dtypes)}"
    return None


@node
class PlanKey:
    dtypes: tuple[type[FloatingPoint], ...]
    compute: Compute
    shape: tuple[int, ...]
    epilogue: Epilogue
    has_bias: bool
    alignments: tuple[int, ...]
    stored: Stored
    numerics: tuple[str, int, int, int, ArithmeticSpec | None]

    def matches(self, problem: Problem) -> bool:
        return (
            self.dtypes == problem.dtypes
            and self.compute == problem.precision
            and self.shape == problem.shape
            and self.epilogue == problem.epilogue
            and self.numerics == problem.numerics_key
        )


def plan_key(problem: Problem, pointers: Pointers, stored: Stored) -> PlanKey:
    """Pure key: changing addresses only matters when their guaranteed alignment changes."""
    return PlanKey(
        problem.dtypes,
        problem.precision,
        problem.shape,
        problem.epilogue,
        pointers[3] is not None,
        tuple(min(256, pointer & -pointer) if pointer else 0 for pointer in pointers),
        stored,
        problem.numerics_key,
    )


def _placed(operands: Operands) -> tuple[Pointers, Stored]:
    """The addresses of the operands, and whether `a` and `b` are held transposed."""
    (a, a_transposed), (b, b_transposed) = libraries.matrix_address(operands.a), libraries.matrix_address(operands.b)
    bias = libraries.address(operands.bias) if operands.bias is not None else None
    return (a, b, libraries.address(operands.out), bias), (a_transposed, b_transposed)


class Plan:
    def __init__(self, handle: int, problem: Problem, pointers: Pointers, stored: Stored) -> None:
        if reason := _refusal(problem):
            raise Declined(reason)
        if any(dtype in _FP8 for dtype in problem.dtypes) and stored != TN:
            raise LayoutDeclined(
                f"cuBLASLt FP8 {_names(problem.dtypes)} requires TN (A transposed, B not, in column-major terms): "
                "pass a dense a and a b held as the transposed view of an (n, k) matrix, `b_nk.T`"
            )
        self.api = api = bindings()
        cublas = _cublas()
        self.bias: int | None = None
        self.layouts: list[int] = []
        compute, scalar = compute_type(problem.precision, problem.dtypes), _SCALARS.get(problem.dtypes, ctypes.c_float)
        self.alpha, self.beta = scalar(1), scalar(0)
        try:
            with ExitStack() as cleanup:
                emulation = _emulation(api, cleanup, problem.options.mantissa_bits) if _fp64_emulated(problem) else None
                self.desc = api.matmul_desc_create(
                    cublas.ComputeType[compute],
                    libraries.data_type(f64 if scalar is ctypes.c_double else f32),
                )
                cleanup.callback(bindings().matmul_desc_destroy, self.desc)
                if emulation is not None:
                    self._attribute(bindings().MatmulDescAttribute.EMULATION_DESCRIPTOR, ctypes.c_void_p(emulation))
                self._attribute(
                    bindings().MatmulDescAttribute.EPILOGUE,
                    ctypes.c_int(api.Epilogue[_EPILOGUES[problem.epilogue]]),
                )
                self._attribute(
                    bindings().MatmulDescAttribute.BIAS_DATA_TYPE,
                    ctypes.c_int(libraries.data_type(_bias_type(problem))),
                )
                if problem.options.sm_count > 0:
                    self._attribute(
                        bindings().MatmulDescAttribute.SM_COUNT_TARGET,
                        ctypes.c_int(problem.options.sm_count),
                    )
                if problem.arithmetic and problem.arithmetic.fast_accumulation:
                    self._attribute(bindings().MatmulDescAttribute.FAST_ACCUM, ctypes.c_int8(1))
                self.set_bias(pointers[3])
                m, n, k = problem.shape
                a_transposed, b_transposed = stored
                for attribute, transposed in (
                    (bindings().MatmulDescAttribute.TRANSA, b_transposed),
                    (bindings().MatmulDescAttribute.TRANSB, a_transposed),
                ):
                    if transposed:
                        self._attribute(attribute, ctypes.c_int(cublas.Operation.T))
                for dtype, rows, columns in (
                    (problem.dtypes[1], *((k, n) if b_transposed else (n, k))),
                    (problem.dtypes[0], *((m, k) if a_transposed else (k, m))),
                    (problem.dtypes[2], n, m),
                ):
                    layout = api.matrix_layout_create(libraries.data_type(dtype), rows, columns, rows)
                    cleanup.callback(bindings().matrix_layout_destroy, layout)
                    self.layouts.append(layout)
                self.preference = api.matmul_preference_create()
                cleanup.callback(bindings().matmul_preference_destroy, self.preference)
                self._prefer(
                    bindings().MatmulPreferenceAttribute.MAX_WORKSPACE_BYTES,
                    ctypes.c_uint64(problem.options.workspace_bytes),
                )
                alignments = plan_key(problem, pointers, stored).alignments
                for attribute, alignment in (
                    (bindings().MatmulPreferenceAttribute.MIN_ALIGNMENT_A_BYTES, alignments[1]),
                    (bindings().MatmulPreferenceAttribute.MIN_ALIGNMENT_B_BYTES, alignments[0]),
                    (bindings().MatmulPreferenceAttribute.MIN_ALIGNMENT_C_BYTES, alignments[2]),
                    (bindings().MatmulPreferenceAttribute.MIN_ALIGNMENT_D_BYTES, alignments[2]),
                ):
                    self._prefer(attribute, ctypes.c_uint32(alignment))
                self._prefer(
                    bindings().MatmulPreferenceAttribute.REDUCTION_SCHEME_MASK,
                    ctypes.c_uint32(reduction_schemes(problem)),
                )
                self._prefer(bindings().MatmulPreferenceAttribute.IMPL_MASK, ctypes.c_uint64(Units.allowed(problem)))
                results, found = api.MatmulHeuristicResult(), ctypes.c_int()
                left, right, out = self.layouts
                bindings().matmul_algo_get_heuristic(
                    handle,
                    self.desc,
                    left,
                    right,
                    out,
                    out,
                    self.preference,
                    1,
                    results.ptr,
                    ctypes.addressof(found),
                )
                if found.value == 0:
                    raise Declined(
                        f"no cuBLASLt algorithm for {_names(problem.dtypes)} {problem.shape} {problem.epilogue}"
                    )
                self.result = results
                if self.result.state != cublas.Status.SUCCESS:
                    raise Declined(f"no cuBLASLt algorithm for {problem}: heuristic status {self.result.state}")
                if emulation is not None and not self._emulates():
                    raise Declined(
                        f"cuBLASLt has no FP64 emulation algorithm for {problem.shape} in "
                        f"{problem.options.workspace_bytes} workspace bytes; its heuristic would run native FP64"
                    )
                self._finalizer = weakref.finalize(self, cleanup.pop_all().close)
        except api.cuBLASLtError as error:
            if error.status in (cublas.Status.NOT_SUPPORTED, cublas.Status.INVALID_VALUE):
                raise Declined(f"no cuBLASLt algorithm for {problem}: {error}") from error
            raise

    @cached_property
    def algorithm_id(self) -> int:
        """cuBLASLt's own id for the algorithm its heuristic chose (CUBLASLT_ALGO_CONFIG_ID, a uint32), the number a
        benchmark record names beside the route."""
        value, written = ctypes.c_uint32(), ctypes.c_size_t()
        self.api.matmul_algo_config_get_attribute(
            self.result.ptr,
            self.api.MatmulAlgoConfigAttribute.ID,
            ctypes.addressof(value),
            ctypes.sizeof(value),
            ctypes.addressof(written),
        )
        return value.value

    def _emulates(self) -> bool:
        """Whether the heuristic's algorithm runs FP64 emulation: the per-algorithm capability cuBLASLt reports."""
        supported, written = ctypes.c_int32(), ctypes.c_size_t()
        self.api.matmul_algo_cap_get_attribute(
            self.result.ptr,
            self.api.MatmulAlgoCapAttribute.FLOATING_POINT_EMULATION_SUPPORT,
            ctypes.addressof(supported),
            ctypes.sizeof(supported),
            ctypes.addressof(written),
        )
        return supported.value != 0

    def _attribute(self, attribute: int, value: ctypes.c_int8 | ctypes.c_int | ctypes.c_void_p) -> None:
        self.api.matmul_desc_set_attribute(self.desc, attribute, ctypes.addressof(value), ctypes.sizeof(value))

    def _prefer(self, attribute: int, value: ctypes.c_uint32 | ctypes.c_uint64) -> None:
        self.api.matmul_preference_set_attribute(
            self.preference, attribute, ctypes.addressof(value), ctypes.sizeof(value)
        )

    def set_bias(self, pointer: int | None) -> None:
        if pointer != self.bias:
            self._attribute(self.api.MatmulDescAttribute.BIAS_POINTER, ctypes.c_void_p(pointer))
            self.bias = pointer

    def enqueue(self, handle: int, pointers: Pointers, workspace: tuple[int, int], stream: int) -> None:
        if workspace[1] < self.result.workspace_size:
            raise Declined(f"cuBLASLt needs {self.result.workspace_size} workspace bytes, got {workspace[1]}")
        if workspace[0] % 256 or (workspace[1] and not workspace[0]):
            raise Declined("cuBLASLt workspace must have a nonzero, 256-byte aligned address")
        self.set_bias(pointers[3])
        left, right, out = self.layouts
        self.api.matmul(
            handle,
            self.desc,
            ctypes.addressof(self.alpha),
            pointers[1],
            left,
            pointers[0],
            right,
            ctypes.addressof(self.beta),
            pointers[2],
            out,
            pointers[2],
            out,
            self.result.ptr,
            workspace[0],
            workspace[1],
            stream,
        )


class Session:
    def __init__(self) -> None:
        self.plans: BoundedMap[PlanKey, Plan] = BoundedMap()
        self.scratch: weakref.WeakKeyDictionary[Stream, libraries.Scratch] = weakref.WeakKeyDictionary()
        self._handle: int | None = None
        self._handle_lock = threading.Lock()

    @property
    def handle(self) -> int:
        with self._handle_lock:
            if self._handle is None:
                self._handle = bindings().create()
                self._finalizer = weakref.finalize(self, bindings().destroy, self._handle)
            return self._handle

    def plan(self, problem: Problem, pointers: Pointers, stored: Stored) -> Plan:
        key = plan_key(problem, pointers, stored)
        try:
            return self.plans[key]
        except KeyError:
            return self.plans.setdefault(key, Plan(self.handle, problem, pointers, stored))

    def workspace(self, stream: Stream, nbytes: int) -> Vector[u8]:
        """The workspace of `stream` grown to `nbytes`; an outgrown buffer lives on while kept work reads it."""
        try:
            scratch = self.scratch[stream]
        except KeyError:
            scratch = self.scratch[stream] = libraries.Scratch(stream.device)
        scratch.at_least(nbytes)
        return scratch.buffer


def _launch(
    session: Session,
    plan: Plan,
    pointers: Pointers,
    operands: Operands,
    stream: Stream,
    workspace: Vector[u8] | None,
    nbytes: int,
) -> None:
    """Enqueue `plan` on the operands at `pointers` in `workspace` on `stream`, then keep the operands and the
    workspace until it completes."""
    address = (0, 0) if workspace is None else (libraries.address(workspace), nbytes)
    plan.enqueue(session.handle, pointers, address, libraries.handle(stream))
    stream.keep(
        *(held for held in (operands.a, operands.b, operands.out, operands.bias, workspace) if held is not None)
    )


_sessions = libraries.PerThread(Session)


@cache
def _wheel_unavailable() -> str | None:
    return libraries.unavailable(version)


class CublasLt(MatmulCandidate):
    precisions = frozenset(Compute)
    name, op, origin = "cublaslt", Op.MATMUL, Origin.VENDOR
    guarantees = frozenset({Reproducibility.NATIVE, Reproducibility.REPEATABLE})

    def algorithm(self, problem: Problem, operands: Operands) -> str:
        """The heuristic's algorithm for these operands, named by cuBLASLt's own id: `cublaslt:<id>`."""
        return f"{self.name}:{_sessions().plan(problem, *_placed(operands)).algorithm_id}"

    def unavailable(self, target: Target) -> str | None:
        if "cublaslt" not in target.libraries:
            return f"cuBLASLt multiplies NVIDIA device memory, and {target.arch} is not NVIDIA"
        return _wheel_unavailable()

    def refusal(self, problem: Problem, target: Target) -> str | None:
        if "cublaslt" not in target.libraries:
            return f"cuBLASLt multiplies NVIDIA device memory, and {target.arch} is not NVIDIA"
        fast = problem.arithmetic is not None and problem.arithmetic.fast_accumulation
        if fast and not (isinstance(target, NV) and target.sm in _FAST_ACCUM_SM):
            return (
                f"cuBLASLt FAST_ACCUM has an effect only on Ada (sm_89) and Hopper (sm_90), so {target.arch} "
                "would ignore it; drop fast_accumulation=True or run on one of those targets"
            )
        if any(dtype in _FP8 for dtype in problem.dtypes) and not (isinstance(target, NV) and target.sm >= FP8_SM):
            return f"cuBLASLt multiplies FP8 on sm_{FP8_SM} and later, and {target.arch} is older"
        return _refusal(problem)

    def capturable(self, problem: Problem, operands: Operands | None = None) -> bool:
        if operands is not None:
            try:
                placed = _placed(operands)
            except Declined:
                return False
            return plan_key(problem, *placed) in _sessions().plans
        return any(key.matches(problem) for key in _sessions().plans)

    def effective(self, problem: Problem, environ: Mapping[str, str]) -> ArithmeticSpec:
        return effective_arithmetic(problem, environ)

    def opaque(self, problem: Problem, target: Target) -> OpaqueBehavior | None:
        """The FP8 accumulation or the reduced compute this routine runs, whichever the call selects.

        Without FAST_ACCUM cuBLASLt promotes to f32 between instructions, so what it fuses is the target's own FP8
        matrix instruction."""
        if _fast_accumulation(problem):
            return opaque_for(target, "accumulate.fp8.fast")
        if _is_fp8(problem):
            return opaque_for(target, "accumulate.fp8") or opaque_for(target, "accumulate.fp8.mma")
        operation = _OPAQUE_OPERATIONS.get(compute_type(problem.precision, problem.dtypes))
        return None if operation is None else opaque_for(target, operation)

    def stream_refusal(self, problem: Problem, streams: int, environ: Mapping[str, str]) -> str | None:
        """cuBLAS keeps a workspace per stream, so repeatable bits need one stream or the documented variable."""
        repeatable = problem.contract.reproducibility is Reproducibility.REPEATABLE
        if streams > 1 and repeatable and _WORKSPACE not in environ:
            return (
                f"{streams} streams are in use and {_WORKSPACE} is unset; cuBLAS repeats its bits only under one "
                f"stream and one workspace configuration, so set {_WORKSPACE} as the cuBLAS reproducibility section "
                "documents"
            )
        return None

    def library_version(self) -> str:
        try:
            return str(version())
        except ImportError, OSError, RuntimeError, AttributeError:
            return "unavailable"

    def prepare(self, problem: Problem, operands: Operands, stream: Stream) -> Callable[[], None]:
        """The launch of this product with its plan, pointers, workspace and stream handle found once.

        The call it returns only enqueues the plan and keeps what the plan reads until it completes.
        """
        session = _sessions()
        pointers, stored = _placed(operands)
        plan = session.plan(problem, pointers, stored)
        nbytes = plan.result.workspace_size
        workspace = session.workspace(stream, nbytes) if nbytes else None
        address = (0, 0) if workspace is None else (libraries.address(workspace), nbytes)
        handle, queue = session.handle, libraries.handle(stream)
        held = tuple(
            each for each in (operands.a, operands.b, operands.out, operands.bias, workspace) if each is not None
        )

        def run() -> None:
            plan.enqueue(handle, pointers, address, queue)
            stream.keep(*held)

        return run

    def run(self, problem: Problem, operands: Operands, stream: Stream) -> None:
        session = _sessions()
        pointers, stored = _placed(operands)
        plan = session.plan(problem, pointers, stored)
        nbytes = plan.result.workspace_size
        workspace = session.workspace(stream, nbytes) if nbytes else None
        _launch(session, plan, pointers, operands, stream, workspace, nbytes)


def multiply(
    operands: Operands,
    shape: tuple[int, ...],
    dtype: type[FloatingPoint],
    epilogue: Epilogue = Epilogue.NONE,
    *,
    stream: Stream,
    workspace: Vector[u8] | None = None,
) -> None:
    """Direct row-major multiply on `stream` in a caller-owned workspace; planning is cached per thread."""
    nbytes = 0 if workspace is None else workspace.shape[0]
    problem = Problem(Op.MATMUL, (dtype,) * 3, shape, LibOptions(workspace_bytes=nbytes), epilogue)
    session = _sessions()
    pointers, stored = _placed(operands)
    _launch(session, session.plan(problem, pointers, stored), pointers, operands, stream, workspace, nbytes)


CANDIDATES = [CublasLt()]
