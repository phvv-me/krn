"""Apple's private readers: the IO registry, the SMC and the IOReport counters, each read without root."""

from .activity import GPUActivity
from .counters import GPUCounters

__all__ = ["GPUActivity", "GPUCounters"]
