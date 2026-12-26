import ctypes
import threading
from abc import abstractmethod
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING

from ..backends.pinned import Pinned, pointers
from ..backends.prepared import Prepared
from ..backends.staged import Staged
from ..runtime.launch_arguments import LaunchTensor
from ..runtime.launcher import current_origin
from .announce import LAUNCHES, Clocked
from .c_arguments import ALIGNMENT, Argument, c_arguments, placed

if TYPE_CHECKING:
    from ..compiler.ir import Kernel
    from ..exceptions.program import PendingLaunch, ProgramErrors
    from ..runtime.api import HostArgument, Stream

type Addresses = ctypes.Array[ctypes.c_void_p]


def _addresses_of(values: Sequence[Argument]) -> Addresses:
    """The address of each C value, where a driver reads a launch's arguments. The caller keeps the values."""
    return (ctypes.c_void_p * len(values))(*map(ctypes.addressof, values))


class CardLaunch(Staged):
    """An encoded launch whose driver reads each argument at an address, which HIP and Level Zero take alike.

    A kernel that can fail takes the address of its launch's failure buffer last, in a value every start writes."""

    def __init__(
        self, kernel: Kernel, grid: tuple[int, int, int], threads: int, arguments: Sequence[HostArgument]
    ) -> None:
        self.kernel, self.grid, self.threads, self.origin = kernel, grid, threads, current_origin()
        self.failure, self.lock, self.placed = ctypes.c_uint64(0), threading.Lock(), placed(arguments)
        self.name, self.written = kernel.name, kernel.writes
        ends = () if kernel.errors is None else (self.failure,)
        self.values: tuple[Argument, ...] = (*c_arguments(kernel.abi, arguments), *ends)
        self.addresses = _addresses_of(self.values)

    @abstractmethod
    def appending(self, stream: Stream, addresses: Addresses) -> Callable[[], None]:
        """The call that queues the kernel on `stream`. The driver reads the arguments at `addresses` each time."""

    @abstractmethod
    def reporting(self, stream: Stream, errors: ProgramErrors) -> tuple[int, Callable[[], PendingLaunch]]:
        """The address of an empty failure buffer for one launch, and what settles it once the launch is queued."""

    def enqueue(self, stream: Stream, arguments: Sequence[HostArgument], append: Callable[[], None]) -> None:
        """Queue the kernel with `append`, and hold `arguments` until it has run."""
        if LAUNCHES.handlers and isinstance(stream, Clocked):
            append = partial(stream.clocked, self.name, append)
        if (errors := self.kernel.errors) is None:
            append()
        else:
            with self.lock:
                self.failure.value, settled = self.reporting(stream, errors)
                append()
                stream.expect(settled())
        stream.produced(arguments[at] for at in self.written)
        stream.keep_launch(self.name, tuple(arguments))

    def prepare(self) -> Prepared | None:
        return PreparedCardLaunch(self) if self.placed and 0 not in self.grid else None

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        if 0 in self.grid:
            stream.produced(arguments[at] for at in self.written)
        else:
            self.enqueue(stream, arguments, self.appending(stream, self.addresses))


class PreparedCardLaunch(Prepared):
    """An encoded launch with a pointer of its own for each tensor argument, which each start writes in place.

    A struct's tensors keep the pointers they were encoded with: a replay takes only the very struct it was made for."""

    def __init__(self, encoded: CardLaunch) -> None:
        super().__init__(encoded.kernel.errors)
        self.encoded, self.lock, values = encoded, threading.Lock(), list(encoded.values)
        self.slots: list[tuple[int, ctypes.c_uint64]] = []
        for place, index in pointers(encoded.kernel.abi):
            values[index] = slot = ctypes.c_uint64()
            self.slots.append((place, slot))
        self.values, self.addresses = values, _addresses_of(values)

    def bind(self, arguments: Sequence[HostArgument]) -> bool:
        """Write each tensor's address, and say whether every one lies on ALIGNMENT bytes."""
        for place, slot in self.slots:
            tensor = arguments[place]
            if not isinstance(tensor, LaunchTensor) or tensor.pointer % ALIGNMENT:
                return False
            slot.value = tensor.pointer
        return True

    def pin(self, stream: Stream, arguments: Sequence[HostArgument]) -> Pinned | None:
        own = PreparedCardLaunch(self.encoded)
        return PinnedCardLaunch(stream, own) if own.bind(arguments) else None

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        with self.lock:
            if self.bind(arguments):
                self.encoded.enqueue(stream, arguments, self.encoded.appending(stream, self.addresses))
                return
        self.encoded.rebound(arguments).start(stream, arguments)


class PinnedCardLaunch(Pinned):
    """A prepared launch held to one call's tensors on one stream, queued by one driver call."""

    __slots__ = ("_append", "_prepared", "_stream")

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        self._prepared.encoded.enqueue(self._stream, arguments, self._append)

    def __init__(self, stream: Stream, prepared: PreparedCardLaunch) -> None:
        self._stream, self._prepared = stream, prepared
        self._append = prepared.encoded.appending(stream, prepared.addresses)

    def hold(self, arguments: Sequence[HostArgument]) -> None:
        if not self._prepared.bind(arguments):
            raise ValueError(f"a pinned launch takes device tensors that start on {ALIGNMENT} bytes")

    def takes(self, arguments: Sequence[HostArgument]) -> bool:
        return placed(arguments)
