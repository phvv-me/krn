"""The driver's instantiated graph behind `NativeGraph`, destroyed with the Python object that holds it."""

import weakref

from cuda.bindings import driver as cu

from .native_graph import NativeGraph
from .native_stream import NativeStream
from .status import check


class CoreGraph(NativeGraph):
    """An executable graph of the driver, which replays on any stream and is destroyed when it is collected."""

    def __init__(self, executable: cu.CUgraphExec) -> None:
        self.executable = executable
        weakref.finalize(self, _destroy, executable)

    def launch(self, stream: NativeStream) -> None:
        check(cu.cuGraphLaunch(self.executable, cu.CUstream(stream.handle))[0], "cuGraphLaunch")


def _destroy(executable: cu.CUgraphExec) -> None:
    cu.cuGraphExecDestroy(executable)
