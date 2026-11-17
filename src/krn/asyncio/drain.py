"""Waiting for the device work queued on streams, bounded, and never abandoned half way."""

import asyncio
import logging
from collections.abc import Iterable

from ..runtime.api import Event, Stream
from ..runtime.settings import current_settings

log = logging.getLogger(__name__)


async def drain(streams: Iterable[Stream], timeout: float | None = None) -> None:
    """Wait until the work queued on `streams` so far has completed, or raise `TimeoutError` after `timeout` seconds.

    With no timeout the bound is `run.drain_seconds`. The error names each stream still busy and the launches pending on
    it. Cancelling the caller does not recall the device work: the wait goes on until the work completes, and only then
    is the cancellation raised, so the caller never resumes while a kernel still reads its tensors. A device failure
    reported during that wait is raised instead, so a task group receives it beside the failure that cancelled it.
    Every stream is waited for before a failure is raised: one failure as it is, several together in one group, and a
    KeyboardInterrupt or SystemExit bare, ahead of the ordinary failures, as asyncio.TaskGroup raises its base error.
    Once every stream has finished, the holds of the launches it finished are released, as `Device.sync` releases them.
    """
    streams = tuple(streams)
    limit = current_settings().run.drain_seconds if timeout is None else timeout
    loop = asyncio.get_running_loop()
    waiting = asyncio.ensure_future(asyncio.gather(*(_settled(stream.record()) for stream in streams)))
    deadline, cancelled = loop.time() + limit, False
    while not waiting.done():
        remaining = deadline - loop.time()
        if remaining <= 0:
            waiting.cancel()
            await asyncio.wait((waiting,))
            if not waiting.cancelled():
                waiting.exception()  # the cancelled gather ends with CancelledError set: retrieved here, not logged
            raise TimeoutError(_busy(streams, limit))
        try:
            await asyncio.wait((waiting,), timeout=remaining)
        except asyncio.CancelledError:
            cancelled = True
    failures = [error for error in waiting.result() if error is not None]
    for stream in streams:
        stream.release()
    if control := next((error for error in failures if not isinstance(error, Exception)), None):
        raise control
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup("the device failed on several streams", failures)
    if cancelled:
        raise asyncio.CancelledError


async def _settled(event: Event) -> BaseException | None:
    """The failure of one stream's work, or None. A host-control exception comes back as a value: raised in this task,
    it would leave the event loop while the other streams still run."""
    try:
        await event
    except asyncio.CancelledError:
        raise
    except BaseException as failure:
        log.debug("a stream failed: the drain raises it once every stream has finished", exc_info=True)
        return failure
    return None


def _busy(streams: tuple[Stream, ...], limit: float) -> str:
    """The message of a drain that ran out of time: each stream with launches still pending, and what they are."""
    busy = [
        f"stream {index} ({stream.describe()['type']}) runs {', '.join(names)}"
        for index, stream in enumerate(streams)
        if (names := stream.pending_launches())
    ]
    return f"drain did not finish within {limit} seconds: {'; '.join(busy) or 'no launch is pending'}"
