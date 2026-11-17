from collections import deque

from ...result.models import ProcessReading


class BoundedSamples(deque[ProcessReading]):
    """The last `maxlen` device readings of one span. An older reading is evicted, and `dropped` counts it."""

    dropped: int

    def __init__(self, maxlen: int) -> None:
        super().__init__(maxlen=maxlen)
        self.dropped = 0

    def append(self, reading: ProcessReading) -> None:
        if len(self) == self.maxlen:
            self.dropped += 1
        super().append(reading)
