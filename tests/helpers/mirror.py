import runpy
import sys
from collections import Counter
from pathlib import Path

import krn
from krn.runtime.api import Device
from krn.runtime.settings import current_settings


def scope() -> Device:
    """Select a usable device matching the configured architecture for this example."""
    arch = current_settings().run.target
    try:
        return next(device for device in krn.devices() if arch in (None, device.target.arch))
    except StopIteration:
        wanted = arch or "any architecture"
        raise LookupError(f"the session has no usable device of {wanted} to run the example on") from None


def launches_line(counts: Counter[str], device: Device) -> str:
    """The `mirror:` line a card run ends with: how many device launches it made, and on which architecture."""
    return f"mirror: {counts['device']} launches on {device.target.arch}\n"


def main(counts: Counter[str], path: Path) -> None:
    """Run the example at `path` on the device, then say how many device launches it made."""
    with scope() as device:
        try:
            runpy.run_path(str(path), run_name="__main__")
        finally:
            sys.stdout.write(launches_line(counts, device))
