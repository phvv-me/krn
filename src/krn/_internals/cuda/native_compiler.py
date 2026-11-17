"""The compiler that turns the NVVM IR krn prints into the PTX and the cubin a device library loads."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from krn._internals.dataclass import value


@value
class Sass:
    """A SASS listing and the version line of the nvdisasm that wrote it, so a listing from another tool is derived
    again."""

    tool: str
    text: str


@value
class Build:
    """What one compile of a kernel leaves: its PTX, its linked cubin and the SASS of that cubin once derived."""

    ptx: str
    cubin: bytes
    sass: Sass | None = None


class NativeCompiler(ABC):
    """Builds PTX and cubins of NVVM IR text for one GPU architecture."""

    @abstractmethod
    def build(self, text: str, flags: Sequence[str], *, lineinfo: bool, debug: bool) -> Build:
        """The PTX and the linked cubin of the NVVM IR module `text` under the libNVVM `flags`, from one compile.
        `lineinfo` and `debug` ask the PTX-to-cubin step to keep the line tables and the full debug information the
        flags ask libNVVM for. A `Cubins` cache keeps the build under the module's identity with those flags."""
