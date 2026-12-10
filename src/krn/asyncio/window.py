import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Iterable
from itertools import islice


async def awindow[T](items: Iterable[Awaitable[T]], depth: int) -> AsyncIterator[T]:
    """Await `items` in order with at most `depth` of them started and not yet yielded."""
    if depth < 1:
        raise ValueError(f"a window needs a depth of at least 1, not {depth}")
    source = iter(items)
    pending: deque[asyncio.Future[T]] = deque(asyncio.ensure_future(item) for item in islice(source, depth))
    try:
        while pending:
            result = await pending.popleft()
            pending.extend(asyncio.ensure_future(item) for item in islice(source, 1))
            yield result
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
