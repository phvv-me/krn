"""cuBLASLt's product of two matrices, each problem planned once a thread."""

import ctypes
import threading
import weakref
from collections.abc import Callable
from contextlib import ExitStack
from enum import IntFlag, auto
from functools import cache
from types import ModuleType

from ..._internals.dataclass import node
from ..._internals.nv import libraries
from ...facts.targets import NV
from ...ops.candidates import Compute, Declined, Operands, Problem
from ...runtime.api import Stream
from ...runtime.budget import BoundedMap
from ...types.numbers.floating import FloatingPoint, bf16, f8e4m3fn, f8e5m2, f16, f32, f64, name_of
from . import cublas

type Pointers = tuple[int, int, int]
type Stored = tuple[bool, bool]
type Dtypes = tuple[type[FloatingPoint], type[FloatingPoint], type[FloatingPoint]]

FP8_SM = 89
EMULATED_WORKSPACE = 2 << 30
_FP8 = (f8e4m3fn, f8e5m2)
_NARROW = (f16, bf16)
_COMPUTE: dict[tuple[Compute, Dtypes], str] = {
    **{(Compute.EXACT, (half, half, out)): "COMPUTE_32F" for half in _NARROW for out in (half, f32)},
    **{
        (Compute.EXACT, (a, b, out)): "COMPUTE_32F"
        for a in _FP8
        for b in _FP8
        if (a, b) != (f8e5m2, f8e5m2)
        for out in (f16, bf16, f32)
    },
    (Compute.EXACT, (f32, f32, f32)): "COMPUTE_32F",
    (Compute.EXACT, (f64, f64, f64)): "COMPUTE_64F",
    (Compute.EMULATED, (f64, f64, f64)): "COMPUTE_64F_EMULATED_FIXEDPOINT",
}
"""The compute type of each product that cuBLASLt documents."""


class Scheme(IntFlag):
    """cublasLtReductionScheme_t, the bits of the REDUCTION_SCHEME_MASK preference (cuBLAS 13.5, section 3.3.27)."""

    INPLACE = auto()
    COMPUTE_TYPE = auto()
    OUTPUT_TYPE = auto()
    ALL = INPLACE | COMPUTE_TYPE | OUTPUT_TYPE

    @classmethod
    def allowed(cls, problem: Problem) -> Scheme:
        """The split reductions the heuristic may pick.

        A product into a half type keeps its partial sums in the compute type, float32. Stored in the output type they
        are rounded to it before the last sum: 27 to 41% of the values of a 100 by 2,048 by 2,048 product were then not
        the float64 product rounded, on sm_86 and sm_89, against 0.03 to 0.4% with this mask and the same times (13.4
        against 12.9 us in bfloat16 and 13.6 against 17.5 in float16 on sm_89; sm_120a picks no such split; December
        12)."""
        return cls.COMPUTE_TYPE if problem.dtypes[2] in _NARROW else cls.ALL


class Units(IntFlag):
    """cublasLtNumericalImplFlags_t, the bits of the IMPL_MASK preference: the unit an algorithm multiplies with is
    bits 0 to 7, its accumulator and input types the bits above."""

    FMA = auto()
    TENSOR = 0xFE
    ALL = 2**64 - 1

    @classmethod
    def allowed(cls, problem: Problem) -> Units:
        """The units the heuristic may pick for `problem`.

        A half product with a vector side keeps to FMA: the tensor cores round their float32 accumulator toward zero,
        which over k / 16 steps costs a matrix-vector product on sm_90 two orders of magnitude of accuracy
        (docs/upstream/nv-cublaslt-half-matvec-hopper)."""
        m, n, _ = problem.shape
        if 1 in (m, n) and all(dtype in _NARROW for dtype in problem.dtypes[:2]):
            return cls.ALL & ~cls.TENSOR
        return cls.ALL


def _emulation(api: ModuleType, cublas: ModuleType, cleanup: ExitStack) -> int:
    """A cublasLtEmulationDesc_t for one FP64 multiply, with as many mantissa bits as the operands need.

    It is EAGER, so emulation runs wherever cuBLAS can run it. The caller's cleanup frees it after the matmul descriptor
    that holds it."""
    handle = api.emulation_desc_create()
    cleanup.callback(api.emulation_desc_destroy, handle)
    dynamic = 0
    for attribute, value in (
        (api.EmulationDescAttribute.STRATEGY, cublas.EmulationStrategy.EAGER),
        (api.EmulationDescAttribute.FIXEDPOINT_MANTISSA_CONTROL, dynamic),
    ):
        cell = ctypes.c_int32(value)
        api.emulation_desc_set_attribute(handle, attribute, ctypes.addressof(cell), ctypes.sizeof(cell))
    return handle


def bindings() -> ModuleType:
    if (found := libraries.binding("nvmath.bindings.cublasLt")) is None:
        raise ImportError("nvmath-python[cu13] is unavailable")
    return found


def _version() -> int:
    api = bindings()
    try:
        return api.get_version()
    except api.cuBLASLtError as error:
        raise RuntimeError(str(error)) from error


@cache
def _unavailable() -> str | None:
    return libraries.unavailable(_version)


def _named(dtypes: tuple[type[FloatingPoint], ...]) -> str:
    return f"({', '.join(name_of(dtype) for dtype in dtypes)})"


@node
class PlanKey:
    """What a plan depends on: an address matters only by the alignment it guarantees."""

    problem: Problem
    alignments: tuple[int, int, int]
    stored: Stored

    @classmethod
    def of(cls, problem: Problem, pointers: Pointers, stored: Stored) -> PlanKey:
        a, b, out = (min(256, pointer & -pointer) if pointer else 0 for pointer in pointers)
        return cls(problem, (a, b, out), stored)


class Plan:
    def __init__(self, handle: int, key: PlanKey, workspace_bytes: int) -> None:
        problem, (a_transposed, b_transposed) = key.problem, key.stored
        dtypes, (m, n, k) = problem.dtypes, problem.shape
        if dtypes[0] in _FP8 and key.stored != (False, True):
            raise Declined(
                "cuBLASLt multiplies FP8 with a dense a and with b as the transposed view of an (n, k) matrix"
            )
        self.api, library = bindings(), cublas.library()
        if library is None:
            raise ImportError("nvmath-python[cu13] is unavailable")
        api, scalar = self.api, ctypes.c_double if dtypes[2] is f64 else ctypes.c_float
        self.alpha, self.beta = scalar(1), scalar(0)
        try:
            with ExitStack() as cleanup:
                emulation = _emulation(api, library, cleanup) if problem.precision is Compute.EMULATED else None
                self.desc = api.matmul_desc_create(
                    library.ComputeType[_COMPUTE[problem.precision, dtypes]],
                    libraries.data_type(f64 if scalar is ctypes.c_double else f32),
                )
                cleanup.callback(api.matmul_desc_destroy, self.desc)
                if emulation is not None:
                    self._describe(api.MatmulDescAttribute.EMULATION_DESCRIPTOR, ctypes.c_void_p(emulation))
                if b_transposed:
                    self._describe(api.MatmulDescAttribute.TRANSA, ctypes.c_int(library.Operation.T))
                if a_transposed:
                    self._describe(api.MatmulDescAttribute.TRANSB, ctypes.c_int(library.Operation.T))
                layouts = []
                for dtype, rows, columns in (
                    (dtypes[1], *((k, n) if b_transposed else (n, k))),
                    (dtypes[0], *((m, k) if a_transposed else (k, m))),
                    (dtypes[2], n, m),
                ):
                    layout = api.matrix_layout_create(libraries.data_type(dtype), rows, columns, rows)
                    cleanup.callback(api.matrix_layout_destroy, layout)
                    layouts.append(layout)
                self.left, self.right, self.out = layouts
                preference = api.matmul_preference_create()
                cleanup.callback(api.matmul_preference_destroy, preference)
                names, (a_aligned, b_aligned, out_aligned) = api.MatmulPreferenceAttribute, key.alignments
                for attribute, value in (
                    (names.MAX_WORKSPACE_BYTES, ctypes.c_uint64(workspace_bytes)),
                    (names.MIN_ALIGNMENT_A_BYTES, ctypes.c_uint32(b_aligned)),
                    (names.MIN_ALIGNMENT_B_BYTES, ctypes.c_uint32(a_aligned)),
                    (names.MIN_ALIGNMENT_C_BYTES, ctypes.c_uint32(out_aligned)),
                    (names.MIN_ALIGNMENT_D_BYTES, ctypes.c_uint32(out_aligned)),
                    (names.REDUCTION_SCHEME_MASK, ctypes.c_uint32(Scheme.allowed(problem))),
                    (names.IMPL_MASK, ctypes.c_uint64(Units.allowed(problem))),
                ):
                    size = ctypes.sizeof(value)
                    api.matmul_preference_set_attribute(preference, attribute, ctypes.addressof(value), size)
                self.result, found = api.MatmulHeuristicResult(), ctypes.c_int()
                operands = self.left, self.right, self.out, self.out
                api.matmul_algo_get_heuristic(
                    handle, self.desc, *operands, preference, 1, self.result.ptr, ctypes.addressof(found)
                )
                if not found.value or self.result.state != library.Status.SUCCESS:
                    raise Declined(f"no cuBLASLt algorithm for {_named(dtypes)} {problem.shape}")
                if emulation is not None and not self._emulates():
                    raise Declined(
                        f"cuBLASLt has no FP64 emulation algorithm for {problem.shape} in {workspace_bytes} workspace "
                        "bytes; its heuristic would run native FP64"
                    )
                self._finalizer = weakref.finalize(self, cleanup.pop_all().close)
        except api.cuBLASLtError as error:
            if error.status in (library.Status.NOT_SUPPORTED, library.Status.INVALID_VALUE):
                raise Declined(f"no cuBLASLt algorithm for {_named(dtypes)} {problem.shape}: {error}") from error
            raise

    def _describe(self, attribute: int, value: ctypes.c_int | ctypes.c_void_p) -> None:
        self.api.matmul_desc_set_attribute(self.desc, attribute, ctypes.addressof(value), ctypes.sizeof(value))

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

    def enqueue(self, handle: int, pointers: Pointers, workspace: tuple[int, int], stream: int) -> None:
        a, b, out = pointers
        alpha, beta = ctypes.addressof(self.alpha), ctypes.addressof(self.beta)
        factors = alpha, b, self.left, a, self.right, beta
        self.api.matmul(handle, self.desc, *factors, out, self.out, out, self.out, self.result.ptr, *workspace, stream)


class Session:
    def __init__(self) -> None:
        self.plans: BoundedMap[PlanKey, Plan | Declined] = BoundedMap()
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

    def plan(self, key: PlanKey, workspace_bytes: int) -> Plan:
        """The plan of a problem, or the refusal it met when it was first planned."""
        if (kept := self.plans.get(key)) is None:
            try:
                kept = Plan(self.handle, key, workspace_bytes)
            except Declined as refused:
                kept = refused
            kept = self.plans.setdefault(key, kept)
        if isinstance(kept, Declined):
            raise kept
        return kept


_sessions = libraries.PerThread(Session)


def prepare(operands: Operands, problem: Problem, stream: Stream | None) -> Callable[[], None]:
    """The launch of a product with its plan, addresses, workspace and stream handle found once."""
    device = operands.out.device
    target, dtypes = device.target, problem.dtypes
    if reason := _unavailable():
        raise Declined(reason)
    if (problem.precision, dtypes) not in _COMPUTE:
        raise Declined(f"cuBLASLt documents no {problem.precision} product of {_named(dtypes)}")
    if dtypes[0] in _FP8 and not (isinstance(target, NV) and target.sm >= FP8_SM):
        raise Declined(f"cuBLASLt multiplies FP8 on sm_{FP8_SM} and later, and {target.arch} is older")
    stream, session = stream or device.launch_stream(), _sessions()
    (a, a_transposed), (b, b_transposed) = libraries.matrix_address(operands.a), libraries.matrix_address(operands.b)
    pointers = a, b, libraries.address(operands.out)
    most = EMULATED_WORKSPACE if problem.precision is Compute.EMULATED else target.library_workspace_bytes
    plan = session.plan(PlanKey.of(problem, pointers, (a_transposed, b_transposed)), most)
    nbytes = plan.result.workspace_size
    held = operands.a, operands.b, operands.out
    workspace = (0, 0)
    if nbytes:
        scratch = libraries.workspace(session.scratch, stream, nbytes)
        workspace, held = (libraries.address(scratch), nbytes), (*held, scratch)
    handle, queue = session.handle, libraries.handle(stream)

    def run() -> None:
        plan.enqueue(handle, pointers, workspace, queue)
        stream.keep(*held)

    return run
