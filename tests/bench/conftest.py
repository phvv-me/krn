import pytest
from kbench.plugin import DEVICES, PLACE, mark

import krn
from krn.facts.targets import CPU
from krn.runtime.host import Device


def pytest_configure(config: pytest.Config) -> None:
    """Every device krn lists, by target architecture, in the order krn lists them."""
    config.stash[DEVICES] = tuple((device.target.arch, device) for device in krn.devices())


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark each placed item `gpu` or `cpu` and by its arch. A session that names no CPU (`-m cpu`, `--bench-places`)
    runs the accelerators alone, since the versions are written for them."""
    for item in items:
        if (place := item.stash.get(PLACE, None)) is not None:
            placed = place[2]
            on_cpu = isinstance(placed, Device) and isinstance(placed.target, CPU)
            item.add_marker(mark(config, "cpu" if on_cpu else "gpu"))
            item.add_marker(mark(config, place[1]))
    if "cpu" in (config.getoption("-m") or "") or config.getoption("--bench-places"):
        return
    off = [item for item in items if item.get_closest_marker("cpu") is not None]
    items[:] = [item for item in items if item.get_closest_marker("cpu") is None]
    config.hook.pytest_deselected(items=off)


@pytest.fixture
def device(request: pytest.FixtureRequest) -> Device:
    """The device of this item. kbench times each call through the host that owns this device."""
    return request.node.stash[PLACE][2]
