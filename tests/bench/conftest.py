import sys
from pathlib import Path

import pytest
from kbench.plugin import DEVICES, Cell, cell_of, mark

import krn
from krn.facts.targets import CPU
from krn.runtime.host import Device

sys.path.insert(0, str(Path(__file__).parent / "common" / "py"))  # the modules the Python versions share


def pytest_configure(config: pytest.Config) -> None:
    """Every device krn lists, by target architecture, in the order krn lists them."""
    config.stash[DEVICES] = tuple((device.target.arch, device) for device in krn.devices())


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark each placed item `gpu` or `cpu` and by its arch. A session that names no CPU (`-m cpu`, `--bench-places`)
    runs the accelerators alone, since the versions are written for them."""
    for item in items:
        if (cell := cell_of(item)) is not None and (place := cell.place) is not None:
            on_cpu = isinstance(place.device, Device) and isinstance(place.device.target, CPU)
            item.add_marker(mark(config, "cpu" if on_cpu else "gpu"))
            item.add_marker(mark(config, place.label))
    if "cpu" in (config.getoption("-m") or "") or config.getoption("--bench-places"):
        return
    off = [item for item in items if item.get_closest_marker("cpu") is not None]
    items[:] = [item for item in items if item.get_closest_marker("cpu") is None]
    config.hook.pytest_deselected(items=off)


@pytest.fixture
def device(cell: Cell[Device]) -> Device:
    """The device of this item. kbench times each call through the host that owns this device."""
    if cell.place is None:
        raise pytest.UsageError("a version that takes `device` needs a session whose conftest lists devices")
    return cell.place.device
