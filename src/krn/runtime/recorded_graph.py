"""A graph that replays the very arguments it was recorded with, as CUDA and Metal record one."""

import operator
from abc import abstractmethod
from typing import ClassVar

from ..errors import TargetError
from .api import Event, Graph, Stream


class RecordedGraph[**P](Graph[P]):
    """Recorded launches that replay only the arguments they were recorded with, on their device's launch stream.

    A call queues the replay and holds the graph until the device passes it. `submit` also records the marker it
    returns, which a plain call does not pay for."""

    kind: ClassVar[str]  # the graph's name in a refusal: CUDA, Metal

    @abstractmethod
    def _queue(self, *args: P.args, **kwargs: P.kwargs) -> Stream:
        """Queue one replay on the device's launch stream and return that stream.

        The stream holds the graph until the device passes the replay, and is the producer of the tensors it writes."""

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> None:
        self._replay(*args, **kwargs)

    def __init__(self, arch: str, *args: P.args, **kwargs: P.kwargs) -> None:
        self._arch = arch
        self._recorded = (args, kwargs)

    def _replay(self, *args: P.args, **kwargs: P.kwargs) -> Stream:
        """Queue one replay of the recorded arguments, refusing any others."""
        recorded_args, recorded_kwargs = self._recorded
        if (
            len(args) != len(recorded_args)
            or any(map(operator.is_not, args, recorded_args, strict=True))
            or (  # the keywords only where some were passed or recorded, as a generator costs more than the test
                (kwargs or recorded_kwargs)
                and (
                    kwargs.keys() != recorded_kwargs.keys()
                    or any(kwargs[name] is not recorded_kwargs[name] for name in kwargs)
                )
            )
        ):
            raise TargetError(
                f"rebinding the arguments of a {self.kind} graph",
                self._arch,
                f"a {self.kind} graph replays the arguments it was recorded with",
                "record a new graph for the new arguments with device.graph(fn, *args)",
            )
        return self._queue(*args, **kwargs)

    def submit(self, *args: P.args, **kwargs: P.kwargs) -> Event:
        return self._replay(*args, **kwargs).record()
