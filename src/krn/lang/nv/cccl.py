import threading
import weakref
from collections.abc import Callable, Sequence
from functools import cache, partial
from math import prod
from types import ModuleType

import numpy as np

from ..._internals import operation
from ..._internals.budget import BoundedMap
from ..._internals.cuda import libraries
from ...backends.pinned import Pinned
from ...facts.targets import NV
from ...frontend.memory import Tensor
from ...layout import layout_of
from ...runtime.api import HostArgument, Stream
from ...runtime.arguments import numpy_dtype
from ...runtime.launcher import HeldLaunch, located
from ...types.numbers.floating import f32, f64
from ...types.numbers.integer import i32, i64, u32, u64

TYPES = (f32, f64, i32, i64, u32, u64)
NAME = "cccl.cumsum"  # the launch's name in the stream's records

# `cuda.compute` keeps one scan object for each element type and kind, whose iterators a call binds before it scans
_binding = threading.Lock()


def library() -> ModuleType | None:
    """The parallel algorithms of CUDA-Python (`cuda.compute`, from the `cuda-cccl` wheel), None where it is absent."""
    return libraries._binding("cuda.compute")


def takes(x: Tensor) -> bool:
    """Whether the device scan sums `x`: an NVIDIA device, dense memory of a type whose sum folds in the type itself,
    and the wheel in the environment."""
    layout = layout_of(x)
    return (
        isinstance(x.device.target, NV)
        and x.dtype in TYPES
        and layout.contiguous
        and layout.row_major
        and library() is not None
    )


class Array:
    """A dense device tensor as `cuda.compute` reads an array: the CUDA array interface, with a NumPy dtype."""

    def __init__(self, tensor: Tensor) -> None:
        if not isinstance(tensor, libraries.CUDAArray):
            raise TypeError(f"{type(tensor).__name__} is not CUDA device memory")
        self.dtype = numpy_dtype(tensor.dtype)
        self.__cuda_array_interface__ = {**tensor.__cuda_array_interface__, "typestr": self.dtype.str, "strides": None}
        self.shape = tuple(tensor.shape)
        self.size = prod(self.shape)


class Queue:
    """One of our streams as `cuda.compute` takes a stream: the CUDA stream protocol."""

    def __init__(self, stream: Stream) -> None:
        self.handle = libraries.handle(stream)

    def __cuda_stream__(self) -> tuple[int, int]:
        return 0, self.handle


@cache
def _zero(dtype: np.dtype) -> np.ndarray:
    """What a sum starts from, as the one-element array the scan reads its initial value from."""
    return np.zeros(1, dtype)


type Bind = Callable[[int, None], None]  # an iterator's `bind_pointer_state`: an address, and no owner to keep


class PinnedScan(Pinned):
    """The device scan of one element type, kind and length on one stream, with its temporary storage (`scratch`). A
    call binds its operands' addresses to the scan object's iterators (`inputs`, `outputs`) and calls its compiled
    function (`run`, bound to all else), where the object's own call first resolves the device's build, the operator,
    the initial value and the stream again, which the held launch fixed when it was made (9.6 us a call on loki's Zen 2,
    this 6.0). `initial` sets the object's initial value back to zero: the object is shared, and another caller may set
    its own. The stream keeps the operands and the storage until the scan completes, and makes the output its own."""

    __slots__ = ("_initial", "_inputs", "_outputs", "_run", "_scratch", "_stream")

    def __init__(
        self,
        inputs: Bind,
        outputs: Bind,
        initial: Callable[[], None],
        run: Callable[[], int],
        stream: Stream,
        scratch: Tensor,
    ) -> None:
        self._inputs, self._outputs, self._initial, self._run = inputs, outputs, initial, run
        self._stream, self._scratch = stream, scratch

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        x, out = arguments
        source, offset = located(x)
        target, at = located(out)
        with _binding:
            self._inputs(source + offset, None)
            self._outputs(target + at, None)
            self._initial()
            self._run()
        self._stream.produced((out,))
        self._stream.keep_launch(NAME, (x, out, self._scratch))

    @property
    def addressed(self) -> bool:
        """True: a call reads each operand's buffer address and where its view starts (`located`)."""
        return True

    def hold(self, arguments: Sequence[HostArgument]) -> None:
        """Nothing: a call reads its operands' addresses itself."""

    def takes(self, arguments: Sequence[HostArgument]) -> bool:
        """Always: the scan reads dense memory of its element type at any address."""
        return True


class Session:
    """The scans of one thread: the held launch of each stream, element type, kind and length, made once and called
    again, and the scratch buffer of each stream, which its scans share in the stream's order."""

    def __init__(self) -> None:
        self.launches: BoundedMap[tuple[Stream, type, bool, int], HeldLaunch] = BoundedMap()
        self.scratch: weakref.WeakKeyDictionary[Stream, libraries.Scratch] = weakref.WeakKeyDictionary()

    def launch(self, x: Tensor, out: Tensor, stream: Stream, exclusive: bool) -> HeldLaunch:
        """The held launch of the scan of `x` into `out` on `stream`, made anew once the context it was made in changed,
        so a held call that records it can replay it."""
        key = (stream, x.dtype, exclusive, x.shape[0])
        if (launch := self.launches.get(key)) is None or not launch.current():
            pinned = self._pinned(x, out, stream, exclusive)
            launch = self.launches[key] = HeldLaunch(pinned, stream, x.device, NAME, operation.generation())
        return launch

    def _pinned(self, x: Tensor, out: Tensor, stream: Stream, exclusive: bool) -> PinnedScan:
        """The scan of `x`'s type, kind and length: its scan object, called once on the device to ask the bytes of
        storage it takes, which binds the object's function for the device."""
        api = library()
        assert api is not None
        held, queue = Array(x), Queue(stream)
        operands = {"d_in": held, "d_out": Array(out), "op": api.OpKind.PLUS, "init_value": _zero(held.dtype)}
        scan = (api.make_exclusive_scan if exclusive else api.make_inclusive_scan)(**operands)
        try:
            scratch = self.scratch[stream]
        except KeyError:
            scratch = self.scratch[stream] = libraries.Scratch(stream.device)
        with _binding:
            nbytes = scan(temp_storage=None, num_items=held.size, stream=queue, **operands)
            storage, inputs, outputs, initial = (
                scratch.at_least(nbytes),
                scan.d_in_cccl,
                scan.d_out_cccl,
                scan.init_value_cccl,
            )
            run = partial(
                scan.device_scan_fn, storage, nbytes, inputs, outputs, held.size, scan.op_cccl, initial, queue.handle
            )
            zero = partial(setattr, initial, "state", initial.state)
            return PinnedScan(inputs.bind_pointer_state, outputs.bind_pointer_state, zero, run, stream, scratch.buffer)


_sessions = libraries.PerThread(Session)


def cumsum(x: Tensor, out: Tensor, stream: Stream, *, exclusive: bool) -> None:
    """Queue the running sum of the vector `x` into `out` on `stream`: the device scan in one pass over the elements,
    the sum of those before each one when `exclusive`. A held call replays it (`krn.lib.held`)."""
    _sessions().launch(x, out, stream, exclusive)((x, out))
