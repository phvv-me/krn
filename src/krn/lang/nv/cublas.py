import ctypes
import threading
import weakref
from collections.abc import Callable
from functools import cache
from importlib import import_module
from math import prod
from types import ModuleType

from ..._internals import operation
from ..._internals.nv import libraries
from ...backends.addressed import Addressed
from ...constants import RECORDED
from ...frontend.memory import Tensor
from ...ops.candidates import Declined
from ...runtime.api import HostArgument, Stream
from ...runtime.held import HeldMap
from ...runtime.launcher import HeldLaunch, located
from ...types.numbers.floating import FloatingPoint, f64

NAME = "cublas.gemm_strided_batched"
FEW = 4
LARGE = 1 << 22

type Stack = tuple[bool, int, int]
type Problem = tuple[type[FloatingPoint], type[FloatingPoint], int, int, int, int, Stack, Stack, Stack]


@cache
def library() -> ModuleType | None:
    """nvmath's cuBLAS bindings, None where the wheel is absent."""
    try:
        return import_module("nvmath.bindings.cublas")
    except ImportError, OSError:
        return None


class Session:
    """The cuBLAS handle of one thread and context, and the held launch of each stream and product."""

    def __init__(self) -> None:
        api = library()
        assert api is not None
        self.handle: int = api.create()
        self.launches: HeldMap[tuple[Stream, Problem], HeldLaunch] = HeldMap(RECORDED)
        self.calling = threading.Lock()
        self._stream = 0
        self._finalizer = weakref.finalize(self, api.destroy, self.handle)

    def set_stream(self, queue: int) -> None:
        """Set the handle to the CUstream `queue` unless it is set there: the caller holds `calling`."""
        if queue != self._stream:
            api = library()
            assert api is not None
            api.set_stream(self.handle, queue)
            self._stream = queue


_sessions = libraries.PerThread(Session)


class PinnedProduct(Addressed):
    """The strided batch product of one problem on one stream: a call sets the session's handle to the stream unless
    it is set there already and queues the product on its operands' addresses, under the session's lock, since a held
    call may replay it on another thread and a handle takes one caller at a time. The stream keeps the operands until
    the product completes, and makes the output its own."""

    __slots__ = ("_queue", "_run", "_session", "_stream")

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        *tensors, alpha, beta = arguments
        assert isinstance(alpha, float) and isinstance(beta, float)
        a, b, out = (address + offset for address, offset in map(located, tensors))
        session = self._session
        with session.calling:
            session.set_stream(self._queue)
            self._run(a, b, out, alpha, beta)
        self._stream.produced((arguments[2],))
        self._stream.keep_launch(NAME, arguments)

    def __init__(self, session: Session, run: Callable[[int, int, int, float, float], None], stream: Stream) -> None:
        self._session, self._run, self._stream, self._queue = session, run, stream, libraries.handle(stream)


def _stack(tensor: Tensor) -> Stack:
    """How a stack holds its matrices: whether by column, the elements between two stored lines, and between matrices.

    The elements of a stored line are adjacent, and the matrices equally spaced, as those of dense leading axes are and
    the same rows of each (a pass of an attention's query rows, a band of a tall matrix)."""
    if not isinstance(tensor, libraries.CUDAArray):
        raise TypeError(f"{type(tensor).__name__} is not CUDA device memory")
    view = tensor.view
    *lead, rows, columns = view.shape
    *outer, last, inner = (stride // view.itemsize for stride in view.byte_strides)
    count, step, spaced = 1, rows * columns, True
    for extent, stride in zip(reversed(lead), reversed(outer), strict=True):
        if extent > 1:
            spaced &= count == 1 or stride == count * step
            count, step = count * extent, stride if count == 1 else step
    if spaced and inner == 1 and last >= columns:
        return False, last, step
    if spaced and last == 1 and inner >= rows:
        return True, inner, step
    raise Declined(
        f"a vendor product of stacks reads equally spaced matrices whose rows or columns are adjacent elements, and an "
        f"operand of shape {tensor.shape} is another strided view; make it dense with .copy()"
    )


def _product(
    api: ModuleType, handle: int, problem: Problem, read: int, written: int
) -> Callable[[int, int, int, float, float], None]:
    """The call of `problem` on the addresses of its operands and of its result, and on its two factors.

    Their values hold `read` and `written` bytes. cuBLAS reads column-major memory, so it is given the transposed
    product `out[p].T = b[p].T @ a[p].T`, whose operands are the same bytes.

    It is one strided batch call, but one gemm a matrix for `FEW` large matrices at most of a type the matrix unit
    does not multiply, which the batch's kernel runs slowly: two float32 products of 1,000 by 1,000 by 64 took an RTX
    4090 83 us as a batch and 21 one by one, and an RTX 5080 34 and 19, where 32 took 166 and 342 (December 11)."""
    operand, result_type, batch, m, k, n, left_stack, right_stack, stack = problem
    (left_held, columns, left_step), (right_held, rows, right_step) = left_stack, right_stack
    _, across, step = stack
    double = operand is f64
    scalar = ctypes.c_double if double else ctypes.c_float
    input_type, output_type = libraries.data_type(operand), libraries.data_type(result_type)
    first = api.Operation.T if right_held else api.Operation.N
    second = api.Operation.T if left_held else api.Operation.N
    compute, algo = api.ComputeType.COMPUTE_64F if double else api.ComputeType.COMPUTE_32F, api.GemmAlgo.DFALT

    def batched(left: int, right: int, result: int, alpha: float, beta: float) -> None:
        scale, keep = scalar(alpha), scalar(beta)
        api.gemm_strided_batched_ex(
            handle,
            first,
            second,
            n,
            m,
            k,
            ctypes.addressof(scale),
            right,
            input_type,
            rows,
            right_step,
            left,
            input_type,
            columns,
            left_step,
            ctypes.addressof(keep),
            result,
            output_type,
            across,
            step,
            batch,
            compute,
            algo,
        )

    def each(left: int, right: int, result: int, alpha: float, beta: float) -> None:
        scale, keep = scalar(alpha), scalar(beta)
        for at in range(batch):
            api.gemm_ex(
                handle,
                first,
                second,
                n,
                m,
                k,
                ctypes.addressof(scale),
                right + at * right_step * read,
                input_type,
                rows,
                left + at * left_step * read,
                input_type,
                columns,
                ctypes.addressof(keep),
                result + at * step * written,
                output_type,
                across,
                compute,
                algo,
            )

    return each if batch <= FEW and read >= 4 and m * k * n >= LARGE else batched


def multiply(a: Tensor, b: Tensor, out: Tensor, stream: Stream, alpha: float = 1.0, beta: float = 0.0) -> None:
    """Queue `out[p] = alpha a[p] @ b[p] + beta out[p]` for every matrix `p` of the stacks on `stream`.

    It is one strided batch call, which keeps the operands until it completes. A held call replays it
    (`krn.ops.held`): the call's own Python took about 30 us of each product of a stored-scores attention on an RTX
    4090's host (December 11)."""
    api = library()
    if api is None or a.shape[-1] == 0:
        raise Declined("cuBLAS strided batch needs its bindings and a nonempty contraction")
    held, across, step = stack = _stack(out)
    if held or (prod(out.shape[:-2]) > 1 and step < out.shape[-2] * across):
        raise Declined(f"a vendor product of stacks writes row-major matrices apart, and `out` of {out.shape} is not")
    *lead, m, k = a.shape
    problem = (a.dtype, out.dtype, prod(lead), m, k, b.shape[-1], _stack(a), _stack(b), stack)
    session = _sessions()
    launch = session.launches.get((stream, problem))
    if fresh := launch is None or not launch.current():
        call = _product(api, session.handle, problem, a.view.itemsize, out.view.itemsize)
        pinned = PinnedProduct(session, call, stream)
        launch = HeldLaunch(pinned, stream, a.device, NAME, operation.generation())
    try:
        launch((a, b, out, float(alpha), float(beta)))
    except api.cuBLASError as error:
        if error.status in (api.Status.NOT_SUPPORTED, api.Status.ARCH_MISMATCH):
            raise Declined(f"cuBLAS cannot run this batched product on {a.device.target.arch}: {error}") from error
        raise
    if fresh:
        session.launches[stream, problem] = launch
