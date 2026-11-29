import ctypes
import threading
import weakref
from functools import cache
from importlib.util import find_spec
from math import prod
from pathlib import Path

from .._internals.budget import BoundedMap
from .._internals.dataclass import value
from ..facts.targets import NV
from ..frontend.memory import Vector
from ..frontend.tensor import Tensor
from ..runtime.api import Stream
from ..types.numbers.floating import FloatingPoint, bf16, f16, f32
from ..types.numbers.integer import u8
from . import lib_nv

LIBRARY = "libcudnn.so.9"
DATA_TYPES: dict[type[FloatingPoint], int] = {f32: 0, f16: 2, bf16: 9}
NCHW = 0
CROSS_CORRELATION = 1
TENSOR_OP_MATH = 1
FMA_MATH = 3
LISTED = 8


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


@value
class Problem:
    """One convolution as cuDNN reads it: the element type, the shapes of the input, the weight and the output, the
    window on each spatial axis, the groups, and whether it is the transpose (cuDNN's backward data pass)."""

    dtype: type[FloatingPoint]
    x: tuple[int, ...]
    w: tuple[int, ...]
    out: tuple[int, ...]
    stride: tuple[int, ...]
    padding: tuple[int, ...]
    dilation: tuple[int, ...]
    groups: int
    transposed: bool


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


def _check(status: int, what: str) -> None:
    if status:
        api = library()
        assert api is not None
        api.cudnnGetErrorString.restype = ctypes.c_char_p
        raise RuntimeError(f"cuDNN: {what} failed with {api.cudnnGetErrorString(status).decode()}")


def _ints(values: tuple[int, ...]) -> ctypes.Array[ctypes.c_int]:
    return (ctypes.c_int * len(values))(*values)


class Plan:
    """The descriptors, the algorithm and the workspace size of one `Problem`, made once."""

    def __init__(self, handle: ctypes.c_void_p, problem: Problem) -> None:
        api = library()
        assert api is not None
        self.problem = problem
        code = DATA_TYPES[problem.dtype]
        self.x, self.out = self._tensor(code, problem.x), self._tensor(code, problem.out)
        self.w, self.conv = ctypes.c_void_p(), ctypes.c_void_p()
        _check(api.cudnnCreateFilterDescriptor(ctypes.byref(self.w)), "the filter descriptor")
        _check(api.cudnnSetFilterNdDescriptor(self.w, code, NCHW, len(problem.w), _ints(problem.w)), "the filter shape")
        _check(api.cudnnCreateConvolutionDescriptor(ctypes.byref(self.conv)), "the convolution descriptor")
        window = (_ints(problem.padding), _ints(problem.stride), _ints(problem.dilation))
        _check(
            api.cudnnSetConvolutionNdDescriptor(self.conv, len(problem.stride), *window, CROSS_CORRELATION, code),
            "the convolution window",
        )
        _check(api.cudnnSetConvolutionGroupCount(self.conv, problem.groups), "the group count")
        math = FMA_MATH if problem.dtype is f32 else TENSOR_OP_MATH
        _check(api.cudnnSetConvolutionMathType(self.conv, math), "the math type")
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
        _check(choose(*order, LISTED, ctypes.byref(found), listed), "the algorithm choice")
        usable = [entry for entry in listed[: found.value] if entry.status == 0]
        if not usable:
            raise RuntimeError(f"cuDNN: no algorithm takes {problem}")
        self.algorithm = usable[0].algo
        nbytes = ctypes.c_size_t()
        _check(measure(*order, self.algorithm, ctypes.byref(nbytes)), "the workspace size")
        self.workspace = nbytes.value

    @staticmethod
    def _tensor(code: int, shape: tuple[int, ...]) -> ctypes.c_void_p:
        api = library()
        assert api is not None
        descriptor = ctypes.c_void_p()
        _check(api.cudnnCreateTensorDescriptor(ctypes.byref(descriptor)), "a tensor descriptor")
        strides = tuple(prod(shape[axis + 1 :]) for axis in range(len(shape)))
        _check(
            api.cudnnSetTensorNdDescriptor(descriptor, code, len(shape), _ints(shape), _ints(strides)), "a tensor shape"
        )
        return descriptor

    def enqueue(self, handle: ctypes.c_void_p, x: int, w: int, out: int, workspace: int) -> None:
        """Queue the convolution on the stream the handle is set to."""
        api = library()
        assert api is not None
        one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
        scratch = (ctypes.c_void_p(workspace), ctypes.c_size_t(self.workspace))
        end = (ctypes.byref(zero), self.out, ctypes.c_void_p(out))
        if self.problem.transposed:
            operands = (self.w, ctypes.c_void_p(w), self.x, ctypes.c_void_p(x))
            run = api.cudnnConvolutionBackwardData
        else:
            operands = (self.x, ctypes.c_void_p(x), self.w, ctypes.c_void_p(w))
            run = api.cudnnConvolutionForward
        _check(run(handle, ctypes.byref(one), *operands, self.conv, self.algorithm, *scratch, *end), "the convolution")


class Session:
    """The cuDNN handle of one thread and context, its plans and the workspace of each stream."""

    def __init__(self) -> None:
        self.plans: BoundedMap[Problem, Plan] = BoundedMap()
        self.scratch: weakref.WeakKeyDictionary[Stream, lib_nv.Scratch] = weakref.WeakKeyDictionary()
        self._handle: ctypes.c_void_p | None = None
        self._lock = threading.Lock()

    @property
    def handle(self) -> ctypes.c_void_p:
        with self._lock:
            if self._handle is None:
                api = library()
                assert api is not None
                self._handle = ctypes.c_void_p()
                _check(api.cudnnCreate(ctypes.byref(self._handle)), "the handle")
            return self._handle

    def plan(self, problem: Problem) -> Plan:
        try:
            return self.plans[problem]
        except KeyError:
            return self.plans.setdefault(problem, Plan(self.handle, problem))

    def workspace(self, stream: Stream, nbytes: int) -> Vector[u8]:
        try:
            scratch = self.scratch[stream]
        except KeyError:
            scratch = self.scratch[stream] = lib_nv.Scratch(stream.device)
        scratch.at_least(nbytes)
        return scratch.buffer


_sessions = lib_nv.PerThread(Session)


def convolve(x: Tensor, w: Tensor, out: Tensor, problem: Problem, stream: Stream) -> None:
    """Queue `out = conv(x, w)` on `stream` through cuDNN, keeping the operands until it completes."""
    api = library()
    assert api is not None
    session = _sessions()
    plan = session.plan(problem)
    workspace = session.workspace(stream, plan.workspace)
    _check(api.cudnnSetStream(session.handle, ctypes.c_void_p(lib_nv.handle(stream))), "the stream")
    plan.enqueue(session.handle, lib_nv.address(x), lib_nv.address(w), lib_nv.address(out), lib_nv.address(workspace))
    stream.keep(x, w, out, workspace)
