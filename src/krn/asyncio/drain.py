import asyncio
import logging
from collections.abc import Iterable

from ..runtime.api import Event, Stream
from ..runtime.settings import current_settings

log = logging.getLogger(__name__)


async def adrain(streams: Iterable[Stream], timeout: float | None = None) -> None:
    """Wait until the work queued on `streams` so far has completed, or raise `TimeoutError` after `timeout` seconds."""
    streams = tuple(streams)
    limit = current_settings().run.drain_seconds if timeout is None else timeout
    loop = asyncio.get_running_loop()
    waiting = asyncio.ensure_future(asyncio.gather(*(_asettled(stream.record()) for stream in streams)))
    deadline, cancelled = loop.time() + limit, False
    while not waiting.done():
        remaining = deadline - loop.time()
        if remaining <= 0:
            waiting.cancel()
            await asyncio.wait((waiting,))
            if not waiting.cancelled():
                waiting.exception()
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


async def _asettled(event: Event) -> BaseException | None:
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
