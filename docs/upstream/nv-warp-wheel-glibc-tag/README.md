# warp-lang's aarch64 wheel needs GLIBC 2.35 under a manylinux_2_34 tag

The PyPI wheel `warp_lang-1.20.0-py3-none-manylinux_2_34_aarch64.whl` (and every release back to 1.16.0 carries the
same tag) installs on a glibc 2.34 system, since pip and uv trust the tag, and then fails at import:

```
Failed to load the shared library '.../site-packages/warp/bin/warp.so': /lib64/libc.so.6: version `GLIBC_2.35' not found
```

`warp.so` imports one symbol of glibc 2.35, `_dl_find_object`; nothing else needs more than 2.34:

```sh
objdump -T warp/bin/warp.so | grep -o 'GLIBC_2\.3[5-9][^ ]* *[a-zA-Z_0-9]*' | sort -u
# GLIBC_2.35  _dl_find_object
```

Seen 2026-12-02 on a GH200 node of Miyabi-G (RHEL 9.8, glibc 2.34): every Warp row of krn's leaderboard board 8 is
`unsupported` with that message. The x86-64 wheel is tagged `manylinux_2_28` and does not show it.

## Workaround in this workspace

The `bench` environment takes conda-forge's `warp-lang` build (`cuda*` variant), which declares `__glibc >=2.34` and
loads on RHEL 9.

## Report

To NVIDIA/warp: either tag the aarch64 wheel `manylinux_2_35_aarch64`, or build it against glibc 2.34 (or older, as
the x86-64 wheel's 2.28) so it loads on RHEL 9 and Grace systems.
