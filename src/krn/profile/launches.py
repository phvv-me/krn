"""Runtime bridge. Inactive call sites perform only a None comparison."""

from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

from .enums import SpanKind

if TYPE_CHECKING:
    from collections.abc import Callable

    from .profiler import Profiler
    from .trace import FunctionFacts

session: Profiler | None = None


def marked(
    name: str,
    target: str,
    stream: int,
    native_handle: Callable[[], int],
    *,
    kind: SpanKind = SpanKind.KERNEL,
    nbytes: int = 0,
    internal: bool = False,
    launch: str = "",
    facts: Callable[[], FunctionFacts] | None = None,
) -> AbstractContextManager[None]:
    """Wrap one native launch, copy or memset in its span while a session collects spans or markers, else do nothing."""
    if session is None:
        return nullcontext()
    return session.marked(
        name, target, stream, native_handle, kind=kind, nbytes=nbytes, internal=internal, launch=launch, facts=facts
    )
