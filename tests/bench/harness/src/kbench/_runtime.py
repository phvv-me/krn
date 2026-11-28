"""The process-wide runtime that the kernel languages share, set up before any of them loads. Torch and the other kernel
languages each load an OpenMP runtime, which a process allows only with KMP_DUPLICATE_LIB_OK set (the bench-metal
environment in mb.toml). Julia runs in a child process of its own, so no Julia runtime shares this one."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
