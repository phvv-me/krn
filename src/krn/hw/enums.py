from enum import IntEnum, StrEnum, auto


class Vendor(IntEnum):
    """A vendor by its PCI id."""

    NV = 0x10DE
    AMD = 0x1002
    INTEL = 0x8086
    APPLE = 0x106B
    ARM = 0x13B5
    UNKNOWN = 0


class DeviceKind(StrEnum):
    CPU = auto()
    GPU = auto()


class MemoryModel(StrEnum):
    """How a device's memory relates to the host's, which decides whether host data is read in place or copied.

    HOST: the device is the host CPU. UNIFIED: one physical memory serves host and device, and kernels read host pages
    at about the speed of their own (Apple silicon, NVIDIA GB10 and Jetson Thor). COHERENT: the device has its own
    memory and reads host memory coherently over a fast link, at a fraction of its own speed (GH200's NVLink-C2C), so
    data a kernel rereads is still copied. DISCRETE: the device's memory sits across a bus, and host data is copied."""

    HOST = auto()
    UNIFIED = auto()
    COHERENT = auto()
    DISCRETE = auto()

    @property
    def shares_host(self) -> bool:
        """Whether kernels read host arrays in place at about the speed of the device's own allocations."""
        return self in {MemoryModel.HOST, MemoryModel.UNIFIED}
