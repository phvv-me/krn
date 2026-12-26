from contextlib import suppress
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
            entries=len(sizes := _payload_sizes(path)),
            nbytes=sum(sizes),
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


def _payload_sizes(store: Path) -> list[int]:
    """The bytes of each payload of an artifact store, a file with an identity record beside it.

    Another process may remove any of them meanwhile."""
    sizes = list[int]()
    for file in store.glob("*"):
        if file.suffix != ".json" and file.with_suffix(".json").exists():
            with suppress(FileNotFoundError):
                sizes.append(file.stat().st_size)
    return sizes
