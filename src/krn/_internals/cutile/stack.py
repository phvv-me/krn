"""The cuda.tile entry points the cuTile backend reaches: whether the package is installed, the visible devices, the
`ct.kernel` function a printed module defines, and its launch on a caller's stream.

Only the backend imports this module. `cuda.tile` and `cuda.core` ship for Linux only, so each is imported inside the
method that needs it, and the backend's module imports anywhere.
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from krn._internals.tile_dsl.stack import TileStack, load_text
from krn.runtime.cuda_launch import LaunchTensor

if TYPE_CHECKING:
    import numpy as np

    from krn.backends._cuda_python import CudaStream

type Argument = np.generic | LaunchTensor
type Function = Callable[..., None]


class CuTileStack(TileStack):
    """The stack's entry points, as class methods so a test puts a fake stack in their place."""

    package = "cuda.tile"

    @classmethod
    def function(cls, text: str, name: str) -> Function:
        """The `ct.kernel` function `name` of a printed module."""
        return getattr(load_text(text, name), name)

    @classmethod
    def launch(
        cls, stream: CudaStream, grid: tuple[int, int, int], function: Function, arguments: Sequence[Argument]
    ) -> None:
        """Queue `function` on `stream`. cuTile reads each array through the CUDA array interface the tensor publishes
        and compiles the function on its first launch. It takes the raw CUstream handle, which the stream's protocol
        names; it rejects a stream object."""
        import cuda.tile as ct

        _, handle = stream.__cuda_stream__()
        ct.launch(handle, grid, function, tuple(arguments))
