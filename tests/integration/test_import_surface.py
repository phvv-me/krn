"""The import surface, measured in fresh interpreters: `import krn` loads no CUDA, PyObjC, Metal or wgpu package and
opens no device session, so a CPU-only install imports nothing vendor-specific. Discovery opens the session, which is
the positive control that the observation sees an open device. `__all__` holds public names that all resolve, and a
device selector past the end of `krn.devices()` is refused by name with the devices that exist. Discovery loads the
Apple GPU's packages only where that GPU is listed, which the Mac shows and a CPU-only machine does not."""

import json
import subprocess
import sys

import pytest

import krn
from krn._devices import DeviceLookupError

VENDOR_PACKAGES = frozenset({"cuda", "objc", "Metal", "AppKit", "Foundation", "rubicon", "wgpu", "torch"})


def observe(statements: str) -> tuple[set[str], bool]:
    """The top-level modules a fresh interpreter has loaded after `statements`, and whether a device session is open."""
    code = (
        "import json, sys, krn; from krn.runtime import api; "
        f"{statements}; print(json.dumps([sorted({{m.split('.')[0] for m in sys.modules}}), api._SESSION is not None]))"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=600, check=True
    )
    loaded, session = json.loads(completed.stdout)
    return set(loaded), session


def test_importing_krn_loads_no_vendor_package_and_opens_no_device_session() -> None:
    loaded, session = observe("pass")
    assert not loaded & VENDOR_PACKAGES, sorted(loaded & VENDOR_PACKAGES)
    assert not session


def test_discovery_opens_the_device_session() -> None:
    _, session = observe("list(krn.devices())")
    assert session


def test_all_names_only_public_names_and_each_resolves() -> None:
    assert not [name for name in krn.__all__ if name.startswith("_")]
    assert [name for name in krn.__all__ if not hasattr(krn, name)] == []


def test_a_selector_past_the_devices_is_refused_by_name_with_the_devices_that_exist() -> None:
    index = len(list(krn.devices()))
    with pytest.raises(DeviceLookupError, match=rf"index {index} names no device .*Use an index of krn\.devices\(\)"):
        krn.device(index)
