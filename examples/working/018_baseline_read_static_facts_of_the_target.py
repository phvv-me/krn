"""The compile target of each device agrees with the target table: its warp size and limits are the hardware's, not a
reading

`device.target` is the compile target of a device's adapter, and `targets.Target.of` reads the same table by
architecture, so the two agree on every device. The warp size of a GPU target and the limits the probe reports
(threads per block, shared memory per block) are static facts of the hardware, which a compiled kernel may depend on,
so the example checks them against the values the hardware states. Free memory and clock speed change between samples
and are not read here. Not shown: a compile-facts record with its fingerprint, which the roadmap names and the source
does not yet define.

Milestone: 0
Topics: targets, warp size, device limits, static facts
Needs: 010_baseline_discover_targets_in_four_levels
"""

import logging

import krn
from krn import targets

log = logging.getLogger("018_baseline_read_static_facts_of_the_target")


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        target = device.target
        assert target.warp_size == targets.Target.of(target.arch).warp_size, target.arch
        if device.kind != "gpu":
            log.info("%s warp %d, the host CPU target", level, target.warp_size)
            continue
        assert target.warp_size == (16 if target.vendor == "intel" else 32), target.warp_size
        limits = device.adapter.limit_facts
        if target.vendor == "apple":
            assert limits.max_threads_per_block == 1024, limits.max_threads_per_block
            assert limits.shared_memory_per_block == 32768, limits.shared_memory_per_block
        log.info(
            "%s warp %d; threads per block %d; shared bytes per block %d",
            level,
            target.warp_size,
            limits.max_threads_per_block,
            limits.shared_memory_per_block,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
