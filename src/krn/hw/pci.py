from pathlib import Path

DEVICES = Path("/sys/bus/pci/devices")
_DISPLAY_CLASS = 0x03


def display_vendors() -> frozenset[int] | None:
    """The PCI vendor of each display controller the system lists, or None where it has no PCI tree.

    Every GPU is one, whatever driver holds it, so a vendor's driver library is opened only on a system that has that
    vendor's GPU."""
    if not DEVICES.is_dir():
        return None
    return frozenset(
        int((device / "vendor").read_text(), 16)
        for device in DEVICES.iterdir()
        if int((device / "class").read_text(), 16) >> 16 == _DISPLAY_CLASS
    )
