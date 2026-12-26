"""Survey the NVIDIA, AMD and Apple targets in four levels: library, hardware, emitted source and execution

Each target the host reports, and each target of a fixed list that needs no hardware, is surveyed in four levels. The
library is a vendor library the host inventory lists: the NVIDIA targets need `cublas`, the AMD targets `rocblas` and
the Apple targets `MetalPerformanceShaders`. Hardware is a device of that architecture the host reports. Emission
needs no hardware, so a target the emitter accepts reaches it (gfx942 emits its AMDGPU LLVM IR with no AMD card
present), and a target it refuses logs the refusal. Execution launches `add_two` on the card of this machine and
matches NumPy, which only the target of that card can reach. A target stops at the first level that is missing and logs
why, so a target without its hardware is reported, never crashed.

Milestone: 0
Topics: targets, discovery, capture, emit, devices
Needs: 005_baseline_run_a_hash_and_a_float_kernel_on_every_device
"""

import logging

import numpy as np

import krn
from krn import backends, host, items, kernel, targets
from krn import types as T
from krn.debug import capture, emit
from krn.errors import TargetError

log = logging.getLogger("010_baseline_discover_targets_in_four_levels")
EMIT_ONLY = ("sm_90a", "sm_120a", "gfx942", "apple_m4")
LIBRARY: dict[str, str] = {"nv": "cublas", "amd": "rocblas", "apple": "MetalPerformanceShaders"}


@kernel
def add_two(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] + 2


def survey(system: host.System, device: host.Device, arch: str, discovered: frozenset[str]) -> None:
    with device:
        target = targets.Target.of(arch)
        name = LIBRARY[target.vendor]
        library = name in system.libraries
        log.info("[inspect] %-8s library %s: %s", arch, name, "present" if library else "not found")
        log.info("[inspect] %-8s hardware: %s", arch, "discovered" if arch in discovered else "not discovered")
        try:
            source = emit(capture(add_two, target=target), target)
        except TargetError as error:
            log.info("[capture] %-8s refused: %s", arch, error.instead)
        else:
            assert source, f"{arch} emitted no source"
            log.info("[capture] %-8s emitted %d lines", arch, len(source.splitlines()))
        if not (library and arch in discovered):
            log.info("[capture] skipped: the %s row needs its library and a device of %s", arch, arch)
            return
        if device.target.arch != arch:
            log.info("[capture] skipped: the device of this machine is %s, not %s", device.target.arch, arch)
            return
        values = np.arange(300, dtype=np.float32)
        result = np.zeros_like(values)
        add_two(values, result)
        np.testing.assert_array_equal(result, values + 2)
        log.info("[device %s] %s executed: %d values agree with numpy", device.target.arch, arch, values.size)


def main() -> None:
    backend = backends.nv
    log.info(
        "[inspect] backend %s: %s",
        backend.name,
        "available" if backend.is_available() else backend.unavailable_reason(),
    )
    device = krn.device()
    system = host.System()
    discovered = frozenset(
        adapter.target.arch
        for adapter in system.adapters
        if adapter.target is not None and adapter.target.vendor in LIBRARY
    )
    for arch in sorted(discovered | set(EMIT_ONLY)):
        survey(system, device, arch, discovered)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
