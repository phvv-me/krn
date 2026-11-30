"""The Apple Neural Engine (the NPU), reached through the private in-memory compiler that PyObjC calls without signing
(CONTRIBUTING rules 22 and 24): an open, experimental surface.

A program is MIL text that `_ANEInMemoryModel` compiles and loads in memory through the `aned` daemon, and evaluates on
IOSurface buffers. An IOSurface can wrap the pages of a Metal buffer (the `IOSurfaceAddress` property), so the engine
reads and writes a krn tensor in place, with no copy. The engine is a float16 matrix accelerator: its arithmetic is
float16 end to end, so only a float16 product runs here. It runs whole programs, at 0.1 ms or more each, so a kernel
cannot call it: it serves host products, alone or beside the GPU (`Npu`, a route of `lib.matmul`).

A process holds about 128 loaded programs, so `programs` keeps `LOADED` of them, the most recently used, and unloads the
oldest when another arrives (roadmap/15-backends-bindings/apple-study.md).
"""

import ctypes
import ctypes.util
import logging
import mmap
import shutil
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec
from typing import TYPE_CHECKING

from ..._internals.metal_guards import metal_tensor
from ...facts.targets import Apple, Target
from ...frontend.memory import Matrix
from ...layout import layout_of
from ...lib.candidates import Declined, Epilogue, LayoutDeclined, MatmulCandidate, Op, Operands, Origin, Problem
from ...runtime.api import Stream
from ...types.numbers.floating import f16
from . import mps

if TYPE_CHECKING:
    import Metal
    from objc import _ANEInMemoryModel, _ANEInMemoryModelDescriptor, _ANERequest

    from ...backends._metal import MetalStorage

log = logging.getLogger(__name__)
FRAMEWORK = "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework"
IOSURFACE = "/System/Library/Frameworks/IOSurface.framework/IOSurface"
QOS = 21
LOADED = 100  # the programs kept loaded: the process holds about 128, and the daemon counts every one
EXTENT = 16384  # the most one dimension of a tensor the engine takes (65,536 from the M5)
LANE = 32  # elements: a row of the engine's tensors is dense where its bytes are a multiple of 64
PAGE = mmap.PAGESIZE
# seconds a program takes whatever its size (0.100 ms at 256 cubed, 0.34 ms in place at 1024 cubed)
NPU_LATENCY = 120e-6
SPLIT_LATENCY = 100e-6  # seconds a product costs for running on both devices: the GPU's command buffer and the wait
GPU_LATENCY = 40e-6  # seconds a MPS product takes beyond its arithmetic (86 us at 512 cubed)
GPU_RATE = 6.0e12  # FLOP/s of MPS on this GPU for large float16 products (5.8 to 6.1)
SPLIT_FLOP = 1 << 32  # the products below this run on one device: at 1024 cubed (2.1e9) every split measured slower
ADVANTAGE = 1.08  # the factor a split must beat the GPU alone by, which the model's error does not reach
MIL_HEADER = (
    "program(1.3)\n"
    '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, {"coremlc-version", "3505.4.1"}, '
    '{"coremltools-component-milinternal", ""}, {"coremltools-version", "9.0"}})]\n{\n'
)


class Compilation(RuntimeError):
    """The daemon refused a program at compile, load or evaluation; the message is its error text."""


@dataclass(frozen=True)
class Runtime:
    """The classes of the private framework and the C functions that make and release surfaces, loaded once."""

    model: type[_ANEInMemoryModel]
    descriptor: type[_ANEInMemoryModelDescriptor]
    request: type[_ANERequest]
    surface: int  # the class `_ANEIOSurfaceObject` as a pointer, which `objectWithIOSurface:` is sent to
    send: ctypes.CDLL
    io: ctypes.CDLL
    foundation: ctypes.CDLL


@cache
def runtime() -> Runtime:
    """Load AppleNeuralEngine and tell PyObjC which arguments of its calls are error outputs."""
    import objc
    from Foundation import NSObject  # noqa: F401  (loaded before the private classes, which subclass it)

    objc.loadBundle("AppleNeuralEngine", {}, bundle_path=FRAMEWORK)
    out = {"type": b"^@", "type_modifier": objc._C_OUT, "null_accepted": True}
    for selector, index in (
        (b"compileWithQoS:options:error:", 4),
        (b"loadWithQoS:options:error:", 4),
        (b"evaluateWithQoS:options:request:error:", 5),
        (b"unloadWithQoS:error:", 3),
    ):
        objc.registerMetaDataForSelector(b"_ANEInMemoryModel", selector, {"arguments": {index: out}})
    send = ctypes.CDLL(ctypes.util.find_library("objc"))
    send.objc_getClass.restype = send.sel_registerName.restype = send.objc_msgSend.restype = ctypes.c_void_p
    send.objc_getClass.argtypes = [ctypes.c_char_p]
    send.sel_registerName.argtypes = [ctypes.c_char_p]
    send.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    io = ctypes.CDLL(IOSURFACE)
    io.IOSurfaceCreate.restype = ctypes.c_void_p
    io.IOSurfaceCreate.argtypes = [ctypes.c_void_p]
    foundation = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
    foundation.CFRelease.argtypes = [ctypes.c_void_p]
    return Runtime(
        model=objc.lookUpClass("_ANEInMemoryModel"),
        descriptor=objc.lookUpClass("_ANEInMemoryModelDescriptor"),
        request=objc.lookUpClass("_ANERequest"),
        surface=send.objc_getClass(b"_ANEIOSurfaceObject"),
        send=send,
        io=io,
        foundation=foundation,
    )


def unavailable_reason() -> str | None:
    """Why the engine cannot run a program on this machine, or None where it can: PyObjC and the private framework."""
    if find_spec("objc") is None or find_spec("Foundation") is None:
        return "PyObjC is not installed on this machine"
    try:
        runtime()
    except (ImportError, OSError, ValueError) as failure:  # the framework is private: how its load fails is its own
        return f"the AppleNeuralEngine framework did not load: {failure}"
    return None


class Surface:
    """An IOSurface over `nbytes` of memory that starts at `address` (a page), which the engine reads and writes. The
    surface does not own the memory: `owner` is the buffer and its mapping, held as long as the surface lives."""

    def __init__(self, address: int, nbytes: int, owner: tuple[Metal.MTLBuffer, memoryview]) -> None:
        import objc
        from Foundation import NSDictionary, NSNumber

        classes = runtime()
        if address % PAGE:
            raise ValueError(f"an IOSurface wraps whole pages, and {address:#x} is not one")
        size = -(-nbytes // PAGE) * PAGE
        properties = {
            "IOSurfaceWidth": size,
            "IOSurfaceHeight": 1,
            "IOSurfaceBytesPerElement": 1,
            "IOSurfaceAllocSize": size,
            "IOSurfaceAddress": NSNumber.numberWithUnsignedLongLong_(address),
        }
        self.reference = classes.io.IOSurfaceCreate(objc.pyobjc_id(NSDictionary.dictionaryWithDictionary_(properties)))
        if not self.reference:
            raise ValueError(f"IOSurface refused to wrap {size} bytes at {address:#x}")
        send = classes.send
        made = send.objc_msgSend(classes.surface, send.sel_registerName(b"objectWithIOSurface:"), self.reference)
        self.object = objc.objc_object(c_void_p=made)
        self.owner = owner
        self._release = classes.foundation.CFRelease

    def __del__(self) -> None:
        self._release(self.reference)


_surfaces: weakref.WeakKeyDictionary[MetalStorage, Surface] = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def surface_of(matrix: Matrix) -> Surface:
    """The surface over the buffer of `matrix`, made once for the buffer and released with it. The engine reads a matrix
    from the start of the surface in dense rows, so a matrix that is a view, strided, or in a buffer that does not
    start on a page is refused by name."""
    held = metal_tensor(matrix)
    layout = layout_of(matrix)
    if held is None or not (layout.contiguous and layout.row_major) or matrix.view.byte_offset:
        raise LayoutDeclined(f"the NPU reads a dense matrix from the start of its buffer, and {matrix.view} is not")
    buffer = held.buffer
    view = buffer.contents().as_buffer(buffer.length())
    address = ctypes.addressof(ctypes.c_char.from_buffer(view))
    if address % PAGE:
        raise LayoutDeclined(f"the NPU reads pages, and the buffer of {matrix.view} starts at {address:#x}")
    with _lock:
        key = held._storage
        if (found := _surfaces.get(key)) is None:
            found = _surfaces[key] = Surface(address, buffer.length(), (buffer, view))
        return found


def matmul_mil(m: int, k: int, n: int) -> str:
    """The MIL of `c = a @ b` for float16 `a` (m, k) and `b` (k, n), both inputs of the program."""
    return (
        MIL_HEADER + f"    func main<ios18>(tensor<fp16, [1, {m}, {k}]> a, tensor<fp16, [1, {k}, {n}]> b) {{\n"
        '        bool tx = const()[name=string("tx"), val=bool(false)];\n'
        '        bool ty = const()[name=string("ty"), val=bool(false)];\n'
        f"        tensor<fp16, [1, {m}, {n}]> c = matmul(transpose_x=tx, transpose_y=ty, x=a, y=b)"
        '[name=string("mm")];\n    } -> (c);\n}\n'
    )


class Program:
    """One MIL program compiled and loaded: a float16 product of (m, k) by (k, n)."""

    def __init__(self, m: int, k: int, n: int) -> None:
        import os

        from Foundation import NSData, NSDictionary, NSTemporaryDirectory

        classes, mil = runtime(), matmul_mil(m, k, n)
        text = NSData.dataWithBytes_length_(mil.encode(), len(mil.encode()))
        descriptor = classes.descriptor.modelWithMILText_weights_optionsPlist_(text, NSDictionary.dictionary(), None)
        if descriptor is None:
            raise Compilation("the daemon returned no descriptor for the program")
        self.model = classes.model.inMemoryModelWithDescriptor_(descriptor)
        self.folder = os.path.join(NSTemporaryDirectory(), self.model.hexStringIdentifier())
        os.makedirs(os.path.join(self.folder, "weights"), exist_ok=True)
        with open(os.path.join(self.folder, "model.mil"), "w") as source:
            source.write(mil)
        for step, call in (
            ("compile", self.model.compileWithQoS_options_error_),
            ("load", self.model.loadWithQoS_options_error_),
        ):
            ok, error = call(QOS, {}, None)
            if not ok:
                raise Compilation(f"{step}: {error}")
        self.shape = (m, k, n)
        self.lock = threading.Lock()
        self._requests: OrderedDict[tuple[int, int, int], tuple[_ANERequest, tuple[Surface, Surface, Surface]]] = (
            OrderedDict()
        )

    def evaluate(self, a: Surface, b: Surface, out: Surface) -> None:
        """Run the product of the matrices in `a` and `b` into `out`, each read or written at the start of its surface,
        and return once it has finished."""
        key = (id(a), id(b), id(out))
        with self.lock:
            if key not in self._requests:
                if len(self._requests) >= REQUESTS:
                    self._requests.popitem(last=False)
                self._requests[key] = (self._request(a, b, out), (a, b, out))
            ok, error = self.model.evaluateWithQoS_options_request_error_(QOS, {}, self._requests[key][0], None)
        if not ok:
            raise Compilation(f"evaluate: {error}")

    @staticmethod
    def _request(a: Surface, b: Surface, out: Surface) -> _ANERequest:
        request = runtime().request
        return request.requestWithInputs_inputIndices_outputs_outputIndices_weightsBuffer_perfStats_procedureIndex_(
            [a.object, b.object], [0, 1], [out.object], [0], None, None, 0
        )

    def unload(self) -> None:
        with self.lock:
            self.model.unloadWithQoS_error_(QOS, None)
            shutil.rmtree(self.folder, ignore_errors=True)


# the requests a program keeps, one for each trio of surfaces it ran on, and with them the trios' buffers: a call that
# allocates its result makes a new trio each time, so more would hold that many results alive
REQUESTS = 2


class Programs:
    """The loaded programs by shape, the most recently used last, at most `limit`: the oldest is unloaded when a program
    past the limit is made."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._items: OrderedDict[tuple[int, int, int], Program] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def get(self, m: int, k: int, n: int) -> Program:
        """The product program of (m, k) by (k, n), compiled and loaded the first time."""
        with self._lock:
            if (key := (m, k, n)) in self._items:
                self._items.move_to_end(key)
                return self._items[key]
            while len(self._items) >= self.limit:
                _, oldest = self._items.popitem(last=False)
                oldest.unload()
                log.info("npu: %d programs are loaded, so the oldest is unloaded", self.limit)
            program = self._items[key] = Program(m, k, n)
            return program


programs = Programs(LOADED)


def multiply(a: Matrix, b: Matrix, out: Matrix, rows: int) -> None:
    """`out[:rows] = a[:rows] @ b` on the engine, in place in the three buffers, and return once it has run. `rows`
    must be a multiple of `LANE`."""
    k, n = b.shape
    programs.get(rows, k, n).evaluate(surface_of(a), surface_of(b), surface_of(out))


def npu_rate(k: int, n: int) -> float:
    """The FLOP/s the engine reaches on a product whose right operand is (k, n), the rows of the left one being many
    (M4 Pro, 2026-11-30): its weights are streamed through the chip once a row block, so the rate falls with their
    size, and a narrow right operand keeps its lanes idle."""
    if n < 512:
        return 4.5e12
    if k * n <= 1 << 22:
        return 11e12
    return 8.1e12 if k * n <= 1 << 24 else 4.0e12


@cache
def rows_of(m: int, n: int, k: int) -> int:
    """The rows of the product (m, k) by (k, n) the engine takes, the rest going to the GPU, which runs MPS on them at
    the same time: the multiple of `LANE` rows whose two times are the nearest to equal, from the model of the two
    devices that the measured splits fit (`NPU_LATENCY` a program, `GPU_LATENCY` a call, the rates above and
    `GPU_RATE`). 0 where the GPU alone is no more than `ADVANTAGE` slower than the best split, which the engine's
    latency decides for the small products."""
    work = 2 * k * n  # FLOP a row
    split = m * work >= SPLIT_FLOP
    npu = {
        rows: NPU_LATENCY + rows * work / npu_rate(k, n) + (SPLIT_LATENCY if rows < m else 0.0)
        for rows in (range(LANE, m + 1, LANE) if split else (m,))
    }
    gpu = {rows: GPU_LATENCY + (m - rows) * work / GPU_RATE if rows < m else 0.0 for rows in npu}
    best = min(npu, key=lambda rows: max(npu[rows], gpu[rows]))
    alone = GPU_LATENCY + m * work / GPU_RATE
    return best if max(npu[best], gpu[best]) * ADVANTAGE < alone else 0


class Npu(MatmulCandidate):
    """The Neural Engine as a route of `lib.matmul`: a float16 product of float16 operands, which it multiplies at
    float16 precision, so no wider operand or result is ever routed here. The engine takes the first rows of the
    output and the GPU's MPS the rest, at the same time."""

    name, op, origin = "npu", Op.MATMUL, Origin.VENDOR

    def unavailable(self, target: Target) -> str | None:
        return unavailable_reason()

    def refusal(self, problem: Problem, target: Target) -> str | None:
        m, n, k = problem.shape
        if not isinstance(target, Apple):
            return f"the NPU is Apple's, and {target.arch} is not"
        if problem.dtypes != (f16, f16, f16):
            return "the NPU multiplies in float16, so it takes float16 operands and a float16 result"
        if problem.epilogue is not Epilogue.NONE:
            return f"the NPU has no {problem.epilogue} epilogue"
        if max(problem.shape) > EXTENT or any(extent % LANE for extent in problem.shape):
            return (
                f"the NPU takes tensors up to {EXTENT} wide and high in whole rows of {LANE}, and this is {(m, n, k)}"
            )
        if not rows_of(m, n, k):
            return (
                f"the GPU alone is as fast for a product of {(m, n, k)}: a program costs the NPU "
                f"{NPU_LATENCY * 1e3:.1f} ms whatever its size"
            )
        return None

    def capturable(self, problem: Problem, operands: Operands | None) -> bool:
        """The engine's evaluation blocks the host and no graph records it."""
        return False

    def run(self, problem: Problem, operands: Operands, stream: Stream) -> None:
        a, b, out = operands.a, operands.b, operands.out
        m, n, k = problem.shape
        rows = rows_of(m, n, k)
        surfaces = surface_of(a), surface_of(b), surface_of(out)
        try:
            program = programs.get(rows, k, n)
            stream.record().wait()
            if rows < m:
                mps.Mps().run_rows(problem, operands, stream, rows)
            program.evaluate(*surfaces)
        except Compilation as refused:
            raise Declined(f"the daemon refused the product of {(m, n, k)}: {refused}") from None
        stream.produced((out,))
        stream.keep(a, b, out)


CANDIDATES = [Npu()]
