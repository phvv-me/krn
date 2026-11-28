"""The device clock of every host: the cache flush before a sample and the synchronization around a call. The flushes
are a memset of max(256 MiB, 4 x L2) on CUDA, a fill of a 512 MiB private buffer on Metal and a read of a 256 MiB array
on the CPU. krn's device timers subclass these, adding only krn's device window and the wait on krn's own queue, so
every language on one machine is flushed by this one code."""

from .cpu import CPUTimer
from .cuda import CUDATimer
from .metal import MetalTimer
from .timer import Timer

__all__ = ["CPUTimer", "CUDATimer", "MetalTimer", "Timer"]
