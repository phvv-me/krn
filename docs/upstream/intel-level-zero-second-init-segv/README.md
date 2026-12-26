# Level Zero loader: a second `zeInitDrivers` faults after one that found no driver

Seen December 19, 2026 on an Ubuntu 26.04.1 host with two NVIDIA cards and no Intel GPU, `libze1` 1.28.2-2, kernel
7.0.0-48.

`repro.py` uses `ctypes` alone. It calls `zeInitDrivers` twice with `ZE_INIT_DRIVER_TYPE_FLAG_GPU`:

```text
call 0: status 0x78000001, 0 drivers
Fatal Python error: Segmentation fault
  Binary file "/usr/lib/x86_64-linux-gnu/libze_loader.so.1", at zeInitDrivers+0xf4
```

Expected: the second call returns `ZE_RESULT_ERROR_UNINITIALIZED` as the first one does. It faulted in 2 runs of 2
(`output.txt`).

In krn the device listing asked for the loader, was refused, and the Intel backend asked again later in the same
process, which ended a whole test session on the RTX 5080 host with exit 139. krn now does two things. `krn.hw` reads
the system's PCI display controllers (`krn.hw.pci.PCI.display_vendors`) and the loader is opened only where one of them
is Intel's, so a machine without an Intel GPU never calls it (owner, 2026-12-19). Where an Intel GPU is listed and the
start still fails, `krn._internals.intel.level_zero.loader` keeps the failed start and raises it again without calling it.

Before filing: rerun on the newest loader release, and search `oneapi-src/level-zero` for `zeInitDrivers` and
`UNINITIALIZED`.
