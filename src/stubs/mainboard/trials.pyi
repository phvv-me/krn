"""Development stub of mainboard.trials: the card lease the CUDA hardware tests take when mainboard is installed.
It mirrors mainboard's own source (mainboard/trials/running/lease.py) so the checkers resolve the import without the
package, which imports duckdb and so re-enables the GIL on a free-threaded build. The tests import it inside a try."""

from pathlib import Path

class Busy(RuntimeError):
    pid: int
    age: float

    def __init__(self, path: Path, pid: int, age: float) -> None: ...

class CardLease:
    @classmethod
    def acquire(cls, card: str, *, home: Path | None = None, ttl: float = ...) -> CardLease: ...
    def release(self) -> None: ...

__all__ = ["Busy", "CardLease"]
