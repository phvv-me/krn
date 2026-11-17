"""The CuTe DSL entry points the CuTe backend reaches: whether the package is installed, the visible devices, the jit
launch of a printed module compiled for its arguments, and that launch on a caller's stream.

Only the backend imports this module. `cutlass` and `cuda.core` ship for Linux only, so each is imported inside the
method that needs it, and the backend's module imports anywhere. CuTe DSL reads the source of each decorated function,
so the printed text is registered with `linecache` under a name of its own, as cuTile's is.
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from krn._internals.tile_dsl.stack import TileStack, load_text
from krn.backends.tile_launch import Argument
from krn.runtime.cuda_launch import LaunchTensor

if TYPE_CHECKING:
    from cutlass.cute import Tensor

    from krn.backends._cuda_python import CudaStream

type Function = Callable[..., None]


class CuteStack(TileStack):
    """The stack's entry points, as class methods so a test puts a fake stack in their place."""

    package = "cutlass"

    @classmethod
    def compile(cls, module: str, name: str, arguments: Sequence[Argument], stream: CudaStream) -> Function:
        """The jit function `<name>_launch` of the printed module, compiled for the types of `arguments`. The stream
        passes its handle, so the compiled function takes the stream as its last argument."""
        import cutlass.cute as cute
        from cuda.bindings.driver import CUstream

        launch = getattr(load_text(module, name), f"{name}_launch")
        return cute.compile(launch, *_tensors(arguments), CUstream(stream.__cuda_stream__()[1]))

    @classmethod
    def launch(cls, stream: CudaStream, function: Function, arguments: Sequence[Argument]) -> None:
        """Queue the compiled `function` on `stream`. CuTe DSL reads each tensor through its DLPack capsule."""
        from cuda.bindings.driver import CUstream

        function(*_tensors(arguments), CUstream(stream.__cuda_stream__()[1]))


def _tensors(arguments: Sequence[Argument]) -> tuple[Tensor | np.generic, ...]:
    """Each device tensor as the CuTe tensor its DLPack capsule describes; a number passes as it is."""
    from cutlass.cute.runtime import from_dlpack

    return tuple(from_dlpack(argument) if isinstance(argument, LaunchTensor) else argument for argument in arguments)
