"""Run an example on a card: the script itself, inside the device scope of the usable device whose architecture is
`KRN_TARGET`, or of the first usable device when that is unset. An example written against `krn.device()` then places
its tensors on that device and launches there, so its own assertions check the device's results.

`example_launch` calls `main` when `KRN_MIRROR` is set.
"""

import os
import runpy
import sys
from collections import Counter

import krn
from krn.runtime.api import Device


def scope() -> Device:
    """The device scope of the usable device of the `KRN_TARGET` architecture, or of the first usable device: launches
    run on that device while the scope is open."""
    arch = os.environ.get("KRN_TARGET")
    try:
        return next(device for device in krn.devices() if arch in (None, device.target.arch))
    except StopIteration:
        wanted = arch or "any architecture"
        raise LookupError(f"the session has no usable device of {wanted} to run the example on") from None


def launches_line(counts: Counter[str], device: Device) -> str:
    """The `mirror:` line a card run ends with: how many device launches it made, and on which architecture."""
    return f"mirror: {counts['device']} launches on {device.target.arch}\n"


def main(counts: Counter[str]) -> None:
    """Run the example named in `sys.argv[1]` on the device, then say how many device launches it made."""
    with scope() as device:
        try:
            runpy.run_path(sys.argv[1], run_name="__main__")
        finally:
            sys.stdout.write(launches_line(counts, device))
