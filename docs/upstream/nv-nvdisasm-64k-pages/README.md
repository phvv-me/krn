# nvdisasm 13.5 segfaults on a 64 KiB page kernel

`nvdisasm` from the `nvidia-cuda-nvdisasm` wheel of CUDA 13.5 (`release 13.5, V13.5.37`, built Oct 12 2026, the
`nvidia/cu13/bin/nvdisasm` of the krn environment) dies with SIGSEGV (exit 139) on a GH200 compute node of Miyabi-G,
whose kernel uses 64 KiB pages (`5.14.0-687.26.1.el9_8.aarch64+64k`). Even `nvdisasm --version` and `--help` crash,
so no input is involved.

The same binary runs on Miyabi-G's login node, which has the same CPU (Neoverse V2, CPU part 0xd4f) and a 4 KiB page
kernel (`5.14.0-687.64.1.el9_8.aarch64`, `getconf PAGESIZE` 4096). On the compute node the site's CUDA 13.2.0 and
12.9 `nvdisasm` run. The crash does not depend on `LD_PRELOAD` (the host preloads `libcufile`), on the stack limit
(unlimited or 8 MiB), or on the environment's `LD_LIBRARY_PATH`.

Seen 2026-12-01 through example 905, which reads the SASS of a kernel and fails on the GH200 with "SASS is not
available on sm_90a: ... nvdisasm (version unknown) could not list the sm_90 cubin".

## Cause

The wheel's binary is laid out for 4 KiB pages only. `readelf -lW` on gold's copy (the same 13.5.37 wheel) shows both
`LOAD` segments aligned to `0x1000`, at virtual addresses that are not multiples of 64 KiB (the writable one at
`0x12ed48` from file offset `0x12dd48`), so a 64 KiB page kernel cannot map them. Every toolkit `nvdisasm` on gold
(CUDA 13.0, 13.2, 13.4 under `/usr/local/cuda-*`) aligns its segments to `0x10000` and runs on both. `ldd` on the
compute node calls the wheel's binary "not a dynamic executable" although `file` reads it as dynamically linked: the
loader cannot map it either. Seen again on December 6 (`krn-check-gh200-nvdisasm-probe`, PBS 4403665): exit -11 with
nothing on stdout or stderr, as krn runs it, with `HOME` moved, and with a bare environment.

## Reproduce

On an aarch64 machine whose kernel uses 64 KiB pages, with the CUDA 13.5 wheel installed:

```sh
pip install nvidia-cuda-nvdisasm==13.5.*
"$(python -c 'import nvidia, pathlib; print(pathlib.Path(nvidia.__path__[0]) / "cu13/bin/nvdisasm")')" --version
echo $?   # 139 on the 64 KiB page kernel, 0 on a 4 KiB page kernel
getconf PAGESIZE
```

The probes ran as Mainboard jobs on miyabi-g's held line (`krn-gh200-1201-nvdisasm-probe`, `-probe-2`, `-probe-3`).

## Report

To NVIDIA (the owner files it): the 13.5 aarch64 `nvdisasm` crashes before reading its arguments on a 64 KiB page
kernel, which RHEL 9's `kernel-64k` and NVIDIA's own Grace systems use; 13.2 and 12.9 do not. Its `LOAD` segments are
aligned to 4 KiB (`readelf -lW`: `Align 0x1000`) where the toolkit's own `nvdisasm` aligns them to 64 KiB, so linking
the wheel's binary with `-z max-page-size=0x10000`, as the toolkit's is, would fix it.
