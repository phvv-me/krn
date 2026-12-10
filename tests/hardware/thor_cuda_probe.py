"""What the CUDA driver, cuda.core, NVML and krn's discovery say about the GPUs: run as a script after importing argv's
modules, or as a pytest plugin (`-p tests.hardware.thor_cuda_probe`) at import and after the conftests load."""

import logging
import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

from cuda.core import Device, system

import krn
from krn.hw import System
from krn.profile.providers.nv.bindings import driver

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("probe")


def report(moment: str) -> None:
    """Log every source's view of the GPUs, labelled by `moment`."""
    log.info("%s: cuInit %s, driver %s", moment, driver.cuInit(0), driver.cuDriverGetVersion())
    status, count = driver.cuDeviceGetCount()
    log.info("%s: cuDeviceGetCount %s %s", moment, status, count)
    for ordinal in range(count):
        try:
            device = Device(ordinal)
            log.info("%s: core device %d %s pci %r", moment, ordinal, device.name, device.pci_bus_id)
        except (RuntimeError, ValueError) as error:  # what hw/devices/nv.py's _visible drops silently
            log.info("%s: core device %d raised %s: %s", moment, ordinal, type(error).__name__, error)
    for index in range(system.get_num_devices()):
        log.info("%s: nvml device %d pci %r", moment, index, system.Device(index=index).pci_bus_id)


def pytest_load_initial_conftests() -> None:
    report("pytest after the initial conftests")


if __name__ == "__main__":
    for name in ("cuda-core", "cuda-bindings", "cuda-pathfinder", "nvidia-cuda-runtime", "nvidia-nvvm", "torch"):
        try:
            log.info("%s %s", name, version(name))
        except PackageNotFoundError:
            log.info("%s absent", name)
    for module in sys.argv[1:]:
        import_module(module)
        log.info("imported %s first", module)
    report("script")
    found = System()
    log.info("probe failures %s", found.probe_failures)
    for adapter in found.adapters:
        log.info("adapter %s ordinal %s source %s", adapter.name, adapter.ordinal, adapter.source)
        log.info("  arch %s", adapter.architecture)
        log.info("  target %r of %s", adapter.target, type(adapter.target).__mro__)
    log.info("krn.devices %s", list(krn.devices()))
else:
    report("plugin import")
