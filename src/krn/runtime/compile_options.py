"""The optimization levels a backend setting may name. The NVIDIA numerics are libNVVM's own options, derived from each
kernel's contract by `krn.backends._cuda_python.numeric_flags`."""

from enum import StrEnum


class Opt(StrEnum):
    O0 = "0"
    O1 = "1"
    O2 = "2"
    O3 = "3"
    SIZE = "s"
    FAST_COMPILE = "fast-compile"
