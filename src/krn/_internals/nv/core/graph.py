import weakref
from typing import TYPE_CHECKING

from cuda.bindings import driver as cu

from ..status import check

if TYPE_CHECKING:
    from .stream import CoreStream


class CoreGraph:
    """An executable graph of the driver, which replays on any stream and is destroyed when it is collected."""

    def __init__(self, executable: cu.CUgraphExec) -> None:
        self.executable = executable
        weakref.finalize(self, _destroy, executable)

    def launch(self, stream: CoreStream) -> None:
        """Queue one replay of the graph on `stream`, without waiting for it."""
        check(cu.cuGraphLaunch(self.executable, cu.CUstream(stream.handle))[0], "cuGraphLaunch")


def _destroy(executable: cu.CUgraphExec) -> None:
    cu.cuGraphExecDestroy(executable)
