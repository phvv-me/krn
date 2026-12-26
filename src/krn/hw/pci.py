from dataclasses import dataclass
from pathlib import Path

from .native import paths, read_int

_DISPLAY_CLASS = 0x03


@dataclass(frozen=True, slots=True)
class PCI:
    """The PCI devices a system lists in sysfs."""

    root: Path = Path("/sys/bus/pci/devices")

    def display_vendors(self) -> frozenset[int] | None:
        """The PCI vendor of each display controller the system lists, or None where it has no PCI tree.

        A display controller is a device of PCI class 0x03, which every GPU is whatever driver holds it, so a vendor's
        driver library is opened only on a system that has that vendor's GPU."""
        if not self.root.is_dir():
            return None
        return frozenset(
            vendor
            for device in paths(self.root, "*")
            if (read_int(device / "class") or 0) >> 16 == _DISPLAY_CLASS and (vendor := read_int(device / "vendor"))
        )

    def lists_gpu(self, vendor: int) -> bool:
        """Whether the system may hold a GPU of the PCI `vendor`: it lists one, or it has no PCI tree to say."""
        return (vendors := self.display_vendors()) is None or vendor in vendors
