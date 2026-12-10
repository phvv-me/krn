from enum import IntEnum, StrEnum, auto


class Vendor(IntEnum):
    NV = 0x10DE
    AMD = 0x1002
    INTEL = 0x8086
    APPLE = 0x106B
    ARM = 0x13B5
    UNKNOWN = 0


class DeviceKind(StrEnum):
    CPU = auto()
    GPU = auto()
    NPU = auto()
    SOFTWARE = auto()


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


class Group(StrEnum):
    """The groups of a device's capability table, in the order it prints them."""

    DEVICE = auto()
    MEMORY = auto()
    LIMITS = auto()
    FEATURES = auto()
    ELEMENTS = auto()
    LIBRARIES = auto()


class Source(StrEnum):
    """Where an answer came from: the driver at discovery, the architecture's hand-written row, other rows, or a probe
    compile of one kernel that uses it."""

    DRIVER = auto()
    TABLE = auto()
    DERIVED = auto()
    PROBE = auto()


class ElementUse(StrEnum):
    """What a target does with an element type: load and store it, multiply it natively, convert it natively."""

    STORAGE = auto()
    PRODUCT = auto()
    CONVERSION = auto()


class Evidence(StrEnum):
    UUID = auto()
    PCI = auto()
    REGISTRY = auto()
    HOST = auto()
    DESCRIPTOR = auto()


class Severity(StrEnum):
    INFO = auto()
    WARNING = auto()
    ERROR = auto()
