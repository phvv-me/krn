from collections.abc import Mapping

from ...hw.devices.base import Adapter


def arch_config[T](table: Mapping[str, T], *, default: T, gpu: Adapter | None = None) -> T:
    """Select the entry of `table` for `gpu`'s architecture."""
    return default if gpu is None else table.get(gpu.arch_key, default)
