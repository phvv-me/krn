"""The part of `cuda.tile` that krn's cuTile backend calls, for the checkers: cuda-tile ships for Linux only."""

from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from krn.runtime.cuda_launch import LaunchTensor

class CudaStream(Protocol):
    def __cuda_stream__(self) -> tuple[int, int]: ...

def launch(
    stream: int,
    grid: tuple[int, int, int],
    kernel: Callable[..., None],
    args: Sequence[np.generic | LaunchTensor],
    /,
    *,
    programmatic_dependent_launch: bool = False,
) -> None: ...
