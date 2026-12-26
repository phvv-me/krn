import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import wraps

from .runtime.api import Device, devices

__all__ = ["on_each_device", "refuses"]

log = logging.getLogger(__name__)


@contextmanager
def refuses(error_type: type[BaseException], *says: str) -> Generator[None]:
    """Expect `error_type` from the block, with each of `says` in its message, and log the message's first line."""
    try:
        yield
    except error_type as error:
        message = str(error)
        if missing := [text for text in says if text not in message]:
            raise AssertionError(f"{type(error).__name__} says {message!r} without {missing}") from error
        log.info("refused with %s: %s", type(error).__name__, message.partition("\n")[0])
        return
    raise AssertionError(f"expected {error_type.__name__}, but nothing was raised")


def on_each_device(main: Callable[[Device], None]) -> Callable[[], None]:
    """Run `main(device)` for each device of `krn.devices()`, in order, with its label logged before it."""

    @wraps(main)
    def run() -> None:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        for device in devices():
            log.info(device.label)
            main(device)

    return run
