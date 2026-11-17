"""What krn's caches hold now: the compiled programs on disk and the tables on each device, in entries and bytes."""

from pathlib import Path

from .._internals.dataclass import value
from ..runtime.settings import current_settings
from .enums import Tier
from .ledger import ledgers


@value
class Usage:
    """One cache: its name, its tier, where it lives (a directory or a device), how many entries it holds, their bytes,
    and the byte budget that bounds it, None when only a count does."""

    store: str
    tier: Tier
    where: str
    entries: int
    nbytes: int
    budget: int | None = None


def usage() -> tuple[Usage, ...]:
    """Every cache that holds something, the disk stores first and then each device's tables."""
    cache = current_settings().cache
    stores = sorted(path for path in cache.path.glob("*") if path.is_dir()) if cache.path.is_dir() else []
    disk = [
        Usage(
            store=path.name,
            tier=Tier.DISK,
            where=str(path),
            entries=len(payloads := _payloads(path)),
            nbytes=sum(file.stat().st_size for file in payloads),
            budget=cache.disk_bytes,
        )
        for path in stores
    ]
    devices = [
        Usage(
            store="resident",
            tier=Tier.DEVICE,
            where=device.target.arch,
            entries=len(kept),
            nbytes=sum(entry.nbytes for entry in kept),
            budget=cache.device_bytes,
        )
        for device, kept in ledgers().items()
    ]
    return (*(found for found in disk if found.entries), *devices)


def _payloads(store: Path) -> list[Path]:
    """The payloads of an artifact store: each file with an identity record beside it."""
    files = sorted(store.iterdir())
    return [file for file in files if file.suffix != ".json" and file.with_suffix(".json").exists()]
