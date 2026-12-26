from pathlib import Path

_UNITS = {"KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}


def resident_bytes(pci_bus_id: str) -> int:
    """The memory this process holds on the GPU at a PCI address, which Linux counts for each DRM file the process has
    open and shows without root in `/proc/self/fdinfo`. Files of one client show the same count."""
    clients: dict[str, int] = {}
    for entry in Path("/proc/self/fdinfo").iterdir():
        try:
            lines = entry.read_text().splitlines()
        except FileNotFoundError:
            continue
        fields = {name: value.split() for name, _, value in (line.partition(":") for line in lines)}
        if fields.get("drm-pdev") == [pci_bus_id]:
            clients[" ".join(fields["drm-client-id"])] = sum(
                int(value[0]) * (_UNITS[value[1]] if len(value) > 1 else 1)
                for name, value in fields.items()
                if name.startswith("drm-resident-vram")
            )
    return sum(clients.values())
