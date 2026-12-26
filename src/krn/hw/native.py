from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path
from statistics import mean

_CPU_ROOT = Path("/sys/devices/system/cpu")
_MIDR_MODEL = 0xFF00FFF0
"""The implementer and part number of an Arm core's MIDR_EL1, without its variant and revision."""


def read_text(path: str | Path) -> str | None:
    with suppress(OSError):
        return Path(path).read_text().strip()
    return None


def read_int(path: str | Path) -> int | None:
    text = read_text(path)
    with suppress(ValueError):
        return int(text, 0) if text is not None else None
    return None


def cpu_list(text: str) -> frozenset[int]:
    """The CPUs a kernel list names, such as `0-3,8`."""
    return frozenset(
        cpu
        for part in text.split(",")
        if part
        for cpu in range(int(part.partition("-")[0]), int(part.rpartition("-")[2]) + 1)
    )


def _by_model(root: Path) -> dict[str, frozenset[int]]:
    """Arm cores by MIDR model: the fastest model is `performance`, the others `efficiency`."""
    models: dict[int, dict[int, int]] = {}
    for path in paths(root, "cpu[0-9]*"):
        midr, capacity = read_int(path / "regs/identification/midr_el1"), read_int(path / "cpu_capacity")
        if midr is not None and capacity is not None:
            models.setdefault(midr & _MIDR_MODEL, {})[int(path.name.removeprefix("cpu"))] = capacity
    if len(models) < 2:
        return {}
    fastest = max(models, key=lambda model: mean(models[model].values()))
    return {
        "performance": frozenset(models[fastest]),
        "efficiency": frozenset(cpu for model, cpus in models.items() if model != fastest for cpu in cpus),
    }


def core_classes(root: Path = _CPU_ROOT) -> dict[str, frozenset[int]]:
    """The logical CPUs of the `performance` and `efficiency` cores; empty where every core is alike.

    Intel's hybrid sysfs nodes and the Arm core models say which."""
    big, small = (read_text(f"/sys/devices/{name}/cpus") for name in ("cpu_core", "cpu_atom"))
    if big and small:
        return {"performance": cpu_list(big), "efficiency": cpu_list(small)}
    return _by_model(root)


def physical_cores(cpus: Iterable[int], root: Path = _CPU_ROOT) -> int:
    """How many cores `cpus` make up: CPUs that are SMT siblings of one another count once."""
    return len({read_text(root / f"cpu{cpu}/topology/thread_siblings_list") or str(cpu) for cpu in cpus})


def paths(root: str | Path, pattern: str) -> tuple[Path, ...]:
    return tuple(sorted(Path(root).glob(pattern)))


def cache_directories() -> tuple[Path, ...]:
    """The sysfs directory of each cache of each CPU, `cpuN/cache/indexM`."""
    return paths(_CPU_ROOT, "cpu[0-9]*/cache/index[0-9]*")


def pci_id(path: Path) -> str:
    return path.resolve().name


def cgroup_limits(root: Path | None = None, mount: Path = Path("/sys/fs/cgroup")) -> tuple[float | None, int | None]:
    """The tightest CPU quota in cores and memory limit in bytes among a control group and its parents.

    The group is the one at `root`, or this process's own in the hierarchy mounted at `mount`."""
    if root is None:
        membership = read_text("/proc/self/cgroup") or ""
        relative = next((line[3:] for line in membership.splitlines() if line.startswith("0::")), "/")
        root = mount / relative.lstrip("/")
    groups = [root, *(parent for parent in root.parents if parent.is_relative_to(mount))]
    quotas = [
        float(quota[0]) / float(quota[1])
        for group in groups
        if (quota := (read_text(group / "cpu.max") or "max 100000").split())[0] != "max"
    ]
    memory = [limit for group in groups if (limit := read_int(group / "memory.max")) is not None]
    return min(quotas, default=None), min(memory, default=None)


def drm_processes(bus_id: str, root: str | Path = "/proc") -> tuple[tuple[int, int | None], ...]:
    """Visible DRM clients only; permissions can hide other users' processes."""
    clients: set[tuple[int, str]] = set()
    memory: dict[int, int | None] = {}
    for path in paths(root, "[0-9]*/fdinfo/*"):
        text = read_text(path) or ""
        fields = {
            key.strip(): value.strip()
            for line in text.splitlines()
            if ":" in line
            for key, value in [line.split(":", 1)]
        }
        if fields.get("drm-pdev") != bus_id or "drm-client-id" not in fields:
            continue
        pid = int(path.parent.parent.name)
        client = (pid, fields["drm-client-id"])
        if client in clients:
            continue
        clients.add(client)
        regions = [value.split() for key, value in fields.items() if key.startswith("drm-resident-")]
        values = [
            int(value[0]) * {"KiB": 1024, "MiB": 1024**2}.get(value[1] if len(value) > 1 else "", 1)
            for value in regions
            if value and value[0].isdigit()
        ]
        memory[pid] = (memory.get(pid) or 0) + sum(values) if values else memory.get(pid)
    return tuple(sorted(memory.items()))
