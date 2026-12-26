"""Every private call of the Apple Neural Engine, in one place: the `AppleNeuralEngine` framework's in-memory compiler
(`_ANEInMemoryModel`, `_ANERequest`, `_ANEIOSurfaceObject`) reached through PyObjC, which works without signing, and the
IOSurface calls that let the engine read a krn tensor in place. `krn.lang.apple.npu` is the public surface over it; no
other module calls the private classes (CONTRIBUTING rules 22 and 24).

A program is MIL text that `_ANEInMemoryModel` compiles and loads through the `aned` daemon, and evaluates on IOSurface
buffers. An IOSurface made with the `IOSurfaceAddress` property wraps the pages of a Metal buffer, so a tensor is never
copied. A process holds about 128 loaded programs, so `Programs` keeps the most recently used `LOADED` of them. The
daemon runs the requests of one program in turn on one engine, and gives programs that run at once an engine each. It
cancels the first request of one of two programs with the same text, so programs that run at once differ in a name.
"""

import ctypes
import ctypes.util
import logging
import mmap
import os
import shutil
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec
from math import gcd
from typing import TYPE_CHECKING

from ...frontend.tensor import Tensor
from ...layout import layout_of
from ...ops.candidates import Declined, LayoutDeclined
from ...runtime.permission import Permission, check_write
from .guards import metal_tensor

if TYPE_CHECKING:
    import Metal
    from objc import _ANEInMemoryModel, _ANEInMemoryModelDescriptor, _ANERequest

    from .backend import MetalStorage

log = logging.getLogger(__name__)
FRAMEWORK = "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework"
IOSURFACE = "/System/Library/Frameworks/IOSurface.framework/IOSurface"
QOS = 21
LOADED = 100
PAGE = mmap.PAGESIZE
REQUESTS = 2


class Compilation(Declined):
    """The daemon refused a program at compile, load or evaluation; the message is its error text."""


@dataclass(frozen=True)
class Runtime:
    """The classes of the private framework and the C functions that make and release surfaces, loaded once.

    drained: a block that releases at its end what its calls autoreleased, which their thread never does."""

    model: type[_ANEInMemoryModel]
    descriptor: type[_ANEInMemoryModelDescriptor]
    request: type[_ANERequest]
    surface: int
    send: ctypes.CDLL
    io: ctypes.CDLL
    foundation: ctypes.CDLL
    drained: Callable[[], AbstractContextManager[None]]


@cache
def runtime() -> Runtime:
    """Load AppleNeuralEngine and tell PyObjC which arguments of its calls are error outputs."""
    import objc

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
        drained=objc.autorelease_pool,
    )


@cache
def unavailable_reason() -> str | None:
    """Why the engine cannot run a program on this machine, or None where it can: PyObjC and the private framework."""
    if find_spec("objc") is None or find_spec("Foundation") is None:
        return "PyObjC is not installed on this machine"
    try:
        runtime()
    except (ImportError, OSError, ValueError) as failure:
        return f"the AppleNeuralEngine framework did not load: {failure}"
    return None


class Surface:
    """An IOSurface over `nbytes` of memory that starts at `address` (a page), which the engine reads and writes. The
    surface does not own the memory: `owner` is the buffer and its mapping, held as long as the surface lives."""

    reference: int | None = None

    def __del__(self) -> None:
        if self.reference:
            self._release(self.reference)

    def __init__(
        self,
        address: int,
        nbytes: int,
        owner: tuple[Metal.MTLBuffer, memoryview],
        *,
        permission: Permission | None = None,
        arch: str = "apple",
    ) -> None:
        import objc
        from Foundation import NSDictionary, NSNumber

        classes = runtime()
        self._release = classes.foundation.CFRelease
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
        self.permission = permission if permission is not None else Permission()
        self.arch = arch


_surfaces: weakref.WeakKeyDictionary[MetalStorage, dict[int, Surface]] = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def rows_a_page(tensor: Tensor) -> int:
    """The rows between two of `tensor` that start on a page, the first of them its row 0."""
    return PAGE // gcd(PAGE, tensor.view.byte_strides[0])


def surface_of(tensor: Tensor, row: int = 0) -> Surface:
    """The surface over the buffer of `tensor` from row `row`, made once and released with the buffer.

    The engine reads dense rows from the start of a surface, so a tensor that is a view or strided, and a row that does
    not start on a page, are refused by name."""
    held = metal_tensor(tensor)
    layout = layout_of(tensor)
    if held is None or not (layout.contiguous and layout.row_major) or tensor.view.byte_offset:
        raise LayoutDeclined(f"the NPU reads a dense tensor from the start of its buffer, and {tensor.view} is not")
    buffer = held.buffer
    view = buffer.contents().as_buffer(buffer.length())
    offset = row * tensor.view.byte_strides[0]
    address = ctypes.addressof(ctypes.c_char.from_buffer(view)) + offset
    if address % PAGE:
        raise LayoutDeclined(f"the NPU reads pages, and row {row} of {tensor.view} starts at {address:#x}")
    with _lock:
        made = _surfaces.setdefault(held._storage, {})
        if offset not in made:
            made[offset] = Surface(
                address,
                buffer.length() - offset,
                (buffer, view),
                permission=tensor.permission,
                arch=tensor.device.target.arch,
            )
        return made[offset]


class Program:
    """A loaded MIL program. The daemon assigns input and output indices when it compiles the program."""

    def __init__(self, mil: str) -> None:
        from Foundation import NSData, NSDictionary, NSTemporaryDirectory

        classes = runtime()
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
        self.lock = threading.Lock()
        self._requests: OrderedDict[tuple[int, ...], tuple[_ANERequest, tuple[Surface, ...]]] = OrderedDict()

    def bind(
        self, inputs: Mapping[str, Surface], outputs: Mapping[str, Surface]
    ) -> tuple[tuple[Surface, ...], tuple[Surface, ...]]:
        """Arrange surfaces named by MIL symbols into the compiled order used by `evaluate`."""
        ports = self.model.modelAttributes()["ANEFModelDescription"]
        reads = ports["kANEFModelInputSymbolsArrayKey"]
        writes = (name.removesuffix("@output") for name in ports["kANEFModelOutputSymbolsArrayKey"])
        return tuple(inputs[name] for name in reads), tuple(outputs[name] for name in writes)

    def evaluate(self, inputs: Sequence[Surface], outputs: Sequence[Surface]) -> None:
        """Run the program on `inputs` into `outputs`, each read or written at the start of its surface, and return once
        it has finished."""
        surfaces = (*inputs, *outputs)
        key = tuple(id(each) for each in surfaces)
        with self.lock, runtime().drained():
            if key not in self._requests:
                if len(self._requests) >= REQUESTS:
                    self._requests.popitem(last=False)
                self._requests[key] = (self._request(inputs, outputs), surfaces)
            ok, error = self.model.evaluateWithQoS_options_request_error_(QOS, {}, self._requests[key][0], None)
        if not ok:
            raise Compilation(f"evaluate: {error}")

    @staticmethod
    def _request(inputs: Sequence[Surface], outputs: Sequence[Surface]) -> _ANERequest:
        for index, surface in enumerate(outputs):
            check_write(f"output[{index}]", surface.permission, surface.arch)
        request = runtime().request
        return request.requestWithInputs_inputIndices_outputs_outputIndices_weightsBuffer_perfStats_procedureIndex_(
            [each.object for each in inputs],
            list(range(len(inputs))),
            [each.object for each in outputs],
            list(range(len(outputs))),
            None,
            None,
            0,
        )

    def unload(self) -> None:
        with self.lock:
            self.model.unloadWithQoS_error_(QOS, None)
            shutil.rmtree(self.folder, ignore_errors=True)


class Programs:
    """The loaded programs by key, the most recently used last, at most `limit`: the oldest is unloaded when a program
    past the limit is made."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._items: OrderedDict[Hashable, Program] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: Hashable, mil: Callable[[], str]) -> Program:
        """The program of `key`, compiled and loaded from `mil()` the first time."""
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
            while len(self._items) >= self.limit:
                _, oldest = self._items.popitem(last=False)
                oldest.unload()
                log.info("npu: %d programs are loaded, so the oldest is unloaded", self.limit)
            program = self._items[key] = Program(mil())
            return program

    def clear(self) -> None:
        """Unload every program."""
        with self._lock:
            while self._items:
                self._items.popitem(last=False)[1].unload()


programs = Programs(LOADED)


@cache
def _helpers() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(thread_name_prefix="krn-npu")


def evaluate_together(calls: Sequence[Callable[[], None]]) -> None:
    """Run evaluations of different programs at once, one an engine, and return when all are done.

    calls: the first runs on the calling thread and the others on helper threads."""
    waiting = [_helpers().submit(call) for call in calls[1:]]
    try:
        calls[0]()
    finally:
        wait(waiting)
    for each in waiting:
        each.result()
