"""The vendor's own facts about every CUDA device, the cross-check of what `tags.py` measures and the source of a new
target's row in `src/krn/facts/targets.py`: compute capability, multiprocessors, shared memory and registers, caches,
clocks, cluster launch and how the memory is shared with the host. Imports only cuda.core and cuda.bindings, so it runs
on a card krn has no target for yet."""

import logging

from cuda.bindings import driver
from cuda.core import Device

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("vendor")
PROPERTIES = (
    "multiprocessor_count",
    "warp_size",
    "max_threads_per_block",
    "max_threads_per_multiprocessor",
    "max_blocks_per_multiprocessor",
    "max_shared_memory_per_block",
    "max_shared_memory_per_block_optin",
    "max_shared_memory_per_multiprocessor",
    "reserved_shared_memory_per_block",
    "max_registers_per_block",
    "max_registers_per_multiprocessor",
    "l2_cache_size",
    "max_persisting_l2_cache_size",
    "clock_rate",
    "memory_clock_rate",
    "global_memory_bus_width",
    "cluster_launch",
    "cooperative_launch",
    "integrated",
    "unified_addressing",
    "managed_memory",
    "concurrent_managed_access",
    "pageable_memory_access",
    "pageable_memory_access_uses_host_page_tables",
    "direct_managed_mem_access_from_host",
    "host_native_atomic_supported",
    "memory_pools_supported",
    "gpu_direct_rdma_supported",
)


def main() -> None:
    driver.cuInit(0)
    _, version = driver.cuDriverGetVersion()
    _, count = driver.cuDeviceGetCount()
    log.info("driver CUDA %d.%d, %d devices", version // 1000, version % 1000 // 10, count)
    for ordinal in range(count):
        device = Device(ordinal)
        major, minor = device.compute_capability
        log.info("device %d: %s, sm_%d%d", ordinal, device.name, major, minor)
        for name in PROPERTIES:
            try:
                log.info("  %s = %s", name, getattr(device.properties, name))
            except AttributeError:
                log.info("  %s: not in this cuda.core", name)


if __name__ == "__main__":
    main()
