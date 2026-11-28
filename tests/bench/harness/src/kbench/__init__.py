"""Benchmark examples: a version file marks its test with `setup`, and the `kbench` pytest plugin runs each version
under one timing protocol on the host it runs on."""

from . import _runtime
from .marker import setup

__all__ = ["_runtime", "setup"]
