import ctypes
import threading
import weakref
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
from functools import cache
from importlib.util import find_spec
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING

from ..._internals import operation
from ..._internals.budget import BoundedMap
from ..._internals.cuda import libraries
from ...backends.pinned import Pinned
from ...facts.targets import NV
from ...frontend.memory import Vector
from ...frontend.tensor import Tensor
from ...lib.candidates import Declined
from ...runtime.api import Device, HostArgument, Stream
from ...runtime.launcher import HeldLaunch, located
from ...types.numbers.floating import FloatingPoint, bf16, f16, f32
from ...types.numbers.integer import u8

if TYPE_CHECKING:
    from ...lib.convolution.problem import Problem

NAME = "cudnn.convolve"  # the launch's name in the stream's records
LIBRARY = "libcudnn.so.9"
DATA_TYPES: dict[type[FloatingPoint], int] = {f32: 0, f16: 2, bf16: 9}
NCHW = 0
CROSS_CORRELATION = 1
TENSOR_OP_MATH = 1
FMA_MATH = 3
BWD_DATA_FFT = (2, 3)  # CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT and FFT_TILING
BWD_DATA_PRODUCTS = (0, 1)  # CUDNN_CONVOLUTION_BWD_DATA_ALGO_0 and ALGO_1, which multiply the operands' own values
BWD_DATA_WINOGRAD_NONFUSED = 5
FWD_PRODUCTS = (0, 1, 2, 3)  # CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, IMPLICIT_PRECOMP_GEMM, GEMM and DIRECT
LISTED = 8
MOST_ELEMENTS = (1 << 31) - 1  # a descriptor counts a tensor's elements in a C int
# cuDNN 9 geometry refusals: generic, graph pattern, shape, dtype, layout, shared memory and padding.
UNSUPPORTED_PLAN = frozenset((3000, 3001, 3002, 3003, 3004, 3010, 3011))
# cuDNN 9 allocation failures, of host and of device memory: the device is full, which kbench counts as its capacity.
ALLOCATION_FAILED = frozenset((4003, 4004))
# `cudnnConvolutionForward` and `cudnnConvolutionBackwardData` typed, so a call passes plain ints for the addresses:
# the handle, alpha, two operands' descriptors and addresses, the convolution, the algorithm, the workspace and its
# size, beta, and the result's descriptor and address (2.7 of 24.1 us a call on loki built them as ctypes objects)
RUN = ctypes.CFUNCTYPE(
    ctypes.c_int, *(ctypes.c_void_p,) * 7, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, *(ctypes.c_void_p,) * 3
)
SCALES = (ctypes.c_float(1.0), ctypes.c_float(0.0))  # alpha and beta: the result is the convolution alone
ONE, ZERO = map(ctypes.addressof, SCALES)


class Perf(ctypes.Structure):
    """cuDNN's `cudnnConvolutionFwdAlgoPerf_t` and `cudnnConvolutionBwdDataAlgoPerf_t`, which share one layout."""

    _fields_ = (
        ("algo", ctypes.c_int),
        ("status", ctypes.c_int),
        ("time", ctypes.c_float),
        ("memory", ctypes.c_size_t),
        ("determinism", ctypes.c_int),
        ("math_type", ctypes.c_int),
        ("reserved", ctypes.c_int * 3),
    )


@cache
def library() -> ctypes.CDLL | None:
    """cuDNN from the `nvidia-cudnn` wheel of the environment, None where the wheel is absent."""
    try:
        spec = find_spec("nvidia.cudnn")
    except ModuleNotFoundError:
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    path = Path(next(iter(spec.submodule_search_locations))) / "lib" / LIBRARY
    return ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL) if path.is_file() else None


def takes(x: Tensor) -> bool:
    """Whether cuDNN convolves `x`: an NVIDIA device, an element type it has, and the wheel in the environment."""
    return isinstance(x.device.target, NV) and x.dtype in DATA_TYPES and library() is not None


def _check(status: int, what: str, *, planning: bool = False) -> None:
    if status:
        api = library()
        assert api is not None
        api.cudnnGetErrorString.restype = ctypes.c_char_p
        message = f"cuDNN: {what} failed with {api.cudnnGetErrorString(status).decode()}"
        if status in ALLOCATION_FAILED:
            raise MemoryError(message)
        if planning and status in UNSUPPORTED_PLAN:
            raise Declined(message)
        raise RuntimeError(message)


def _ints(values: tuple[int, ...]) -> ctypes.Array[ctypes.c_int]:
    return (ctypes.c_int * len(values))(*values)


class Plan:
    """The descriptors, the algorithm and the workspace size of one `Problem`, made once."""

    def __init__(self, handle: ctypes.c_void_p, problem: Problem) -> None:
        self.problem = problem
        with ExitStack() as resources:
            self._build(handle, problem, resources)
            self._finalizer = weakref.finalize(self, resources.pop_all().close)

    def _build(self, handle: ctypes.c_void_p, problem: Problem, resources: ExitStack) -> None:
        api = library()
        assert api is not None
        code = DATA_TYPES[problem.dtype]
        self.x = self._tensor(code, problem.x, resources)
        self.out = self._tensor(code, problem.out, resources)
        self.w, self.conv = ctypes.c_void_p(), ctypes.c_void_p()
        _check(api.cudnnCreateFilterDescriptor(ctypes.byref(self.w)), "the filter descriptor")
        resources.callback(api.cudnnDestroyFilterDescriptor, self.w)
        _check(
            api.cudnnSetFilterNdDescriptor(self.w, code, NCHW, len(problem.w), _ints(problem.w)),
            "the filter shape",
            planning=True,
        )
        _check(api.cudnnCreateConvolutionDescriptor(ctypes.byref(self.conv)), "the convolution descriptor")
        resources.callback(api.cudnnDestroyConvolutionDescriptor, self.conv)
        window = (_ints(problem.padding), _ints(problem.stride), _ints(problem.dilation))
        _check(
            api.cudnnSetConvolutionNdDescriptor(
                self.conv, len(problem.stride), *window, CROSS_CORRELATION, DATA_TYPES[f32]
            ),
            "the convolution window",
            planning=True,
        )
        _check(api.cudnnSetConvolutionGroupCount(self.conv, problem.groups), "the group count", planning=True)
        # A matrix unit rounds float32 inputs to TF32's 10 bits, which keeps only values drawn from a half type exact.
        math = FMA_MATH if problem.values is f32 else TENSOR_OP_MATH
        _check(api.cudnnSetConvolutionMathType(self.conv, math), "the math type", planning=True)
        found, listed = ctypes.c_int(), (Perf * LISTED)()
        if problem.transposed:
            order = (handle, self.w, self.x, self.conv, self.out)
            choose, measure = (
                api.cudnnFindConvolutionBackwardDataAlgorithm,
                api.cudnnGetConvolutionBackwardDataWorkspaceSize,
            )
        else:
            order = (handle, self.x, self.w, self.conv, self.out)
            choose, measure = api.cudnnFindConvolutionForwardAlgorithm, api.cudnnGetConvolutionForwardWorkspaceSize
        _check(choose(*order, LISTED, ctypes.byref(found), listed), "the algorithm choice", planning=True)
        usable = [entry for entry in listed[: found.value] if entry.status == 0]
        if problem.transposed and problem.dtype is f32:
            # The nonfused Winograd transform exceeded the FP32 error bound on Hopper.
            usable = [entry for entry in usable if entry.algo != BWD_DATA_WINOGRAD_NONFUSED]
        if problem.values is not problem.dtype:
            # An FFT or Winograd transform's values are no half type's, so TF32 rounds them: 0.03 off on GH200.
            products = BWD_DATA_PRODUCTS if problem.transposed else FWD_PRODUCTS
            usable = [entry for entry in usable if entry.algo in products]
        if not usable:
            for entry in listed[: found.value]:
                if entry.status not in UNSUPPORTED_PLAN:
                    _check(entry.status, "the algorithm search")
            raise Declined(f"cuDNN: no algorithm takes {problem}")
        chosen = usable[0]
        if problem.dtype is not f32 and problem.transposed:
            chosen = next((entry for entry in usable if entry.determinism), chosen)
            if problem.dtype is f16:
                # The zero-workspace backward-data variants can round partial sums to FP16.
                chosen = next((entry for entry in usable if entry.algo in BWD_DATA_FFT), chosen)
        if math == TENSOR_OP_MATH:
            _check(
                api.cudnnSetConvolutionMathType(self.conv, chosen.math_type),
                "the selected algorithm's math type",
                planning=True,
            )
        self.algorithm = chosen.algo
        nbytes = ctypes.c_size_t()
        _check(measure(*order, self.algorithm, ctypes.byref(nbytes)), "the workspace size", planning=True)
        self.workspace = nbytes.value
        name = "cudnnConvolutionBackwardData" if problem.transposed else "cudnnConvolutionForward"
        self._run, self._operands = RUN((name, api)), order[1:3]

    @staticmethod
    def _tensor(code: int, shape: tuple[int, ...], resources: ExitStack) -> ctypes.c_void_p:
        api = library()
        assert api is not None
        descriptor = ctypes.c_void_p()
        _check(api.cudnnCreateTensorDescriptor(ctypes.byref(descriptor)), "a tensor descriptor")
        resources.callback(api.cudnnDestroyTensorDescriptor, descriptor)
        strides = tuple(prod(shape[axis + 1 :]) for axis in range(len(shape)))
        _check(
            api.cudnnSetTensorNdDescriptor(descriptor, code, len(shape), _ints(shape), _ints(strides)),
            "a tensor shape",
            planning=True,
        )
        return descriptor

    def enqueue(self, handle: ctypes.c_void_p, x: int, w: int, out: int, workspace: int) -> None:
        """Queue the convolution on the stream the handle is set to."""
        first, second = (w, x) if self.problem.transposed else (x, w)
        lead, other = self._operands
        operands = (lead, first, other, second, self.conv, self.algorithm, workspace, self.workspace)
        _check(self._run(handle, ONE, *operands, ZERO, self.out, out), "the convolution")


class PinnedConvolution(Pinned):
    """The convolution of one problem on one stream with its workspace: a call sets the session's handle to the stream
    unless it is set there already and queues the plan on its operands' addresses, under the session's lock, since a
    held call may replay it on another thread and a handle takes one caller at a time. The stream keeps the operands and
    the workspace until the convolution completes, and makes the output its own."""

    __slots__ = ("_handle", "_plan", "_queue", "_scratch", "_session", "_stream", "_workspace")

    def __init__(self, session: Session, plan: Plan, stream: Stream, workspace: Vector[u8]) -> None:
        self._session, self._handle, self._plan = session, session.handle, plan
        self._stream, self._queue = stream, libraries.handle(stream)
        self._workspace, self._scratch = workspace, libraries.address(workspace)

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        x, w, out = (address + offset for address, offset in map(located, arguments))
        session = self._session
        with session.calling:
            session.set_stream(self._queue)
            self._plan.enqueue(self._handle, x, w, out, self._scratch)
        self._stream.produced((arguments[2],))
        self._stream.keep_launch(NAME, (*arguments, self._workspace))

    @property
    def addressed(self) -> bool:
        """True: a call reads each operand's buffer address and where its view starts (`located`)."""
        return True

    def hold(self, arguments: Sequence[HostArgument]) -> None:
        """Nothing: a call reads its operands' addresses itself."""

    def takes(self, arguments: Sequence[HostArgument]) -> bool:
        """Always: the plan reads dense memory of its element type at any address."""
        return True


class Session:
    """The cuDNN handle of one thread and context, its plans, the held launch of each stream and problem, and the
    workspace of each stream, which its convolutions share in the stream's order."""

    def __init__(self) -> None:
        self.plans: BoundedMap[Problem, Plan] = BoundedMap()
        self.launches: BoundedMap[tuple[Stream, Problem], HeldLaunch] = BoundedMap()
        self.scratch: weakref.WeakKeyDictionary[Stream, libraries.Scratch] = weakref.WeakKeyDictionary()
        self.calling = threading.Lock()  # a handle's stream and the calls queued after it are one caller's
        self._handle: ctypes.c_void_p | None = None
        self._lock = threading.Lock()
        self._stream = 0

    @property
    def handle(self) -> ctypes.c_void_p:
        with self._lock:
            if self._handle is None:
                api = library()
                assert api is not None
                handle = ctypes.c_void_p()
                _check(api.cudnnCreate(ctypes.byref(handle)), "the handle")
                self._finalizer = weakref.finalize(self, api.cudnnDestroy, handle)
                self._handle = handle
            return self._handle

    def launch(self, problem: Problem, stream: Stream, device: Device) -> HeldLaunch:
        """The held launch of `problem` on `stream`, made anew once the context it was made in changed, so a held call
        that records it can replay it."""
        key = (stream, problem)
        if (launch := self.launches.get(key)) is None or not launch.current():
            plan = self.plan(problem)
            pinned = PinnedConvolution(self, plan, stream, self.workspace(stream, plan.workspace))
            launch = self.launches[key] = HeldLaunch(pinned, stream, device, NAME, operation.generation())
        return launch

    def plan(self, problem: Problem) -> Plan:
        try:
            return self.plans[problem]
        except KeyError:
            with self.calling:  # the algorithm search runs on the handle, which a replay on another thread may hold
                return self.plans.setdefault(problem, Plan(self.handle, problem))

    def set_stream(self, queue: int) -> None:
        """Set the handle to the CUstream `queue` unless it is set there: the caller holds `calling`."""
        if queue != self._stream:
            api = library()
            assert api is not None
            _check(api.cudnnSetStream(self.handle, ctypes.c_void_p(queue)), "the stream")
            self._stream = queue

    def workspace(self, stream: Stream, nbytes: int) -> Vector[u8]:
        try:
            scratch = self.scratch[stream]
        except KeyError:
            scratch = self.scratch[stream] = libraries.Scratch(stream.device)
        scratch.at_least(nbytes)
        return scratch.buffer


_sessions = libraries.PerThread(Session)


def images_a_run(problem: Problem) -> int:
    """The images of a run whose tensors each fit a descriptor's count, 0 where one image does not."""
    if prod(problem.w) > MOST_ELEMENTS:
        return 0
    return MOST_ELEMENTS // max(prod(problem.x[1:]), prod(problem.out[1:]))


def convolve(x: Tensor, w: Tensor, out: Tensor, problem: Problem, stream: Stream) -> None:
    """Queue `out = conv(x, w)` on `stream` through cuDNN, keeping the operands until it completes. A held call
    replays it (`krn.lib.held`).

    A descriptor counts its elements in a C int, so a batch past it is queued as runs of whole images, each planned
    by its own shape, as an image's result depends on no other."""
    session, images, step = _sessions(), problem.x[0], images_a_run(problem)
    if step >= images:
        session.launch(problem, stream, x.device)((x, w, out))
        return
    for first in range(0, images, step):
        count = min(step, images - first)
        part = replace(problem, x=(count, *problem.x[1:]), out=(count, *problem.out[1:]))
        operands = (libraries.span(x, first, count), w, libraries.span(out, first, count))
        session.launch(part, stream, x.device)(operands)
