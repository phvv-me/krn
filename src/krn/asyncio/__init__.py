"""Awaitable helpers for device work: waiting for streams, a sliding window over awaitables, and pools of lent slots."""

from .drain import drain
from .slots import Slot, Slots
from .window import window

__all__ = ["Slot", "Slots", "drain", "window"]
