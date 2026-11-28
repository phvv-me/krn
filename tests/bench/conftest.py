"""The device a kernelbench version launches on. kbench's plugin makes one item per device for each version whose setup
takes a `device` argument, and the `device` fixture hands the krn versions the device of their item."""

import pytest
from kbench.plugin import DEVICES, PLACE

import krn
from krn.runtime.host import Device


def pytest_configure(config: pytest.Config) -> None:
    """Every device krn lists, by target architecture, in the order krn lists them."""
    config.stash[DEVICES] = tuple((device.target.arch, device) for device in krn.devices())


@pytest.fixture
def device(request: pytest.FixtureRequest) -> Device:
    """The device of this item. kbench times each call through the host that owns this device."""
    return request.node.stash[PLACE][2]
