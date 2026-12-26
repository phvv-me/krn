"""Shared dispatch for operations on device tensors."""

from .candidates import Declined, NoCandidate
from .general import General

__all__ = ["Declined", "General", "NoCandidate"]
