from abc import ABC, abstractmethod
from collections.abc import Sequence

from ..dataclass import value


@value
class Sass:
    """A SASS listing and the version line of the nvdisasm that wrote it, so a listing from another tool is derived
    again."""

    tool: str
    text: str


@value
class Starved:
    """A link that leaves a multiprocessor few of its threads, as a relink for a launch whose blocks wait reads it.

    A block has `threads` and `shared` bytes, static and dynamic, a multiprocessor holds `held` blocks of the link at
    once, and a thread of it has `local` stack and local bytes."""

    threads: int
    shared: int
    held: int
    local: int


@value
class Build:
    """What one compile of a kernel leaves: its PTX, its linked cubin and the SASS of that cubin once derived.

    `starved` is set where a launch of more blocks than the multiprocessors hold may do better on another link
    (`NativeCompiler.crowded`)."""

    ptx: str
    cubin: bytes
    sass: Sass | None = None
    starved: Starved | None = None


@value
class Linked:
    """A build and the linker's report of it, each the most any of its functions takes.

    `registers` a thread, `shared` the static shared bytes of a block and `local` the stack and local bytes of a
    thread, which a spill grows. A report without them, as the driver's own linker writes, leaves each 0."""

    build: Build
    registers: int
    shared: int
    local: int


class NativeCompiler(ABC):
    """Builds PTX and cubins of NVVM IR text for one GPU architecture."""

    @abstractmethod
    def build(self, text: str, flags: Sequence[str], *, lineinfo: bool, debug: bool, shared: int) -> Build:
        """The PTX and the linked cubin of the NVVM IR module `text` under the libNVVM `flags`, from one compile.

        `lineinfo` and `debug` ask the PTX-to-cubin step to keep the line tables and the full debug information the
        flags ask libNVVM for. `shared` is the dynamic shared bytes a launch gives each block, which with the
        registers bounds the blocks a multiprocessor holds."""

    @abstractmethod
    def crowded(self, text: str, build: Build, *, lineinfo: bool) -> Build:
        """`build` linked again for a launch whose blocks wait, or `build` where no relink pays.

        The blocks wait for a multiprocessor, which holds more of the relink at once. `text` is the module `build`
        came from, and a relink is no longer `starved`."""
