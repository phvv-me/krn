"""The host CPU's caches as its OS lists them: sysfs on Linux, `hw.perflevelN` sysctls on macOS."""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path

from patos import value_dispatch

from .._internals.dataclass import value
from . import native
from .apple import native as apple_native

_SIZE_UNITS = {"K": 1024, "M": 1024**2, "G": 1024**3}
_LEVEL_KEYS = ("logicalcpu", "physicalcpu", "cpusperl2", "l1dcachesize", "l1icachesize", "l2cachesize", "l3cachesize")


@value
class CPUCache:
    """One kind of cache of the host CPU: `instances` copies of `size` bytes, each serving `cpus` logical CPUs.

    kind: `data`, `instruction` or `unified`. cores: the class of the cores it serves (`performance` or `efficiency`),
    None where every core is alike or one cache serves both classes."""

    level: int
    kind: str
    size: int
    line_size: int | None = None
    cpus: int | None = None
    instances: int | None = None
    cores: str | None = None


def _core_class(cpus: frozenset[int], classes: Mapping[int, str]) -> str | None:
    """The one class the `cpus` belong to, None when they span two or the classes are unknown."""
    names = {classes.get(cpu) for cpu in cpus}
    return names.pop() if len(names) == 1 else None


def _ordered(found: Iterable[CPUCache]) -> tuple[CPUCache, ...]:
    return tuple(sorted(found, key=lambda cache: (cache.level, cache.kind, cache.size)))


def _cache_bytes(text: str) -> int | None:
    """The bytes of a sysfs cache size such as `64K`."""
    number = text.rstrip("KMG")
    return int(number) * _SIZE_UNITS.get(text[-1:], 1) if number.isdigit() else None


def _sysfs_cache(path: Path, classes: Mapping[int, str]) -> tuple[frozenset[int], CPUCache] | None:
    """The cache one `index` directory of a CPU describes, with the CPUs that share it."""
    level, kind = native.read_int(path / "level"), native.read_text(path / "type")
    size = _cache_bytes(native.read_text(path / "size") or "")
    if level is None or kind is None or size is None:
        return None
    shared = native.read_text(path / "shared_cpu_list")
    cpus = native.cpu_list(shared) if shared else frozenset({int(path.parent.parent.name.removeprefix("cpu"))})
    line_size = native.read_int(path / "coherency_line_size")
    cache = CPUCache(
        level=level,
        kind=kind.lower(),
        size=size,
        line_size=line_size,
        cpus=len(cpus),
        instances=1,
        cores=_core_class(cpus, classes),
    )
    return cpus, cache


def _mac_level(prefix: str, line_size: int | None, *, split: bool) -> list[CPUCache]:
    """The caches of one `hw.perflevelN`: an L1 for each core, an L2 for each cluster, one L3."""
    logical, physical, per_l2, l1d, l1i, l2, l3 = (apple_native.sysctl_int(f"{prefix}.{key}") for key in _LEVEL_KEYS)
    per_core = logical // physical if logical and physical else None
    name = apple_native.sysctl_text(f"{prefix}.name")
    cores = name.lower() if split and name else None
    rows = [
        (1, "data", l1d, per_core, physical),
        (1, "instruction", l1i, per_core, physical),
        (2, "unified", l2, per_l2, logical // per_l2 if logical and per_l2 else None),
        (3, "unified", l3, logical, 1),
    ]
    return [
        CPUCache(level=level, kind=kind, size=size, line_size=line_size, cpus=cpus, instances=count, cores=cores)
        for level, kind, size, cpus, count in rows
        if size
    ]


@value_dispatch(kind="system")
def caches() -> tuple[CPUCache, ...]:
    """The CPU's caches, smallest level first; empty where the OS lists none."""
    return ()


@caches.register("Linux")
def _linux_caches() -> tuple[CPUCache, ...]:
    classes = {cpu: name for name, cpus in native.core_classes().items() for cpu in cpus}
    found = filter(None, (_sysfs_cache(path, classes) for path in native.cache_directories()))
    distinct = {(cpus, cache.level, cache.kind): cache for cpus, cache in found}
    return _ordered(replace(cache, instances=count) for cache, count in Counter(distinct.values()).items())


@caches.register("Darwin")
def _mac_caches() -> tuple[CPUCache, ...]:
    levels = apple_native.sysctl_int("hw.nperflevels")
    prefixes = [f"hw.perflevel{index}" for index in range(levels)] if levels else ["hw"]
    line_size = apple_native.sysctl_int("hw.cachelinesize")
    split = len(prefixes) > 1
    return _ordered(cache for prefix in prefixes for cache in _mac_level(prefix, line_size, split=split))
