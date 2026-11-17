"""Storage mapping: byte-addressable views and packed sub-byte buffers, checked before any byte is touched.

This package imports nothing from the frontend or the runtime, so they depend on it and not the reverse.
"""

from .packed import PackedAdmission, PackedDescriptor, PackOrder, Support
from .view import LayoutError, Lowering, ViewDescriptor

__all__ = [
    "LayoutError",
    "Lowering",
    "PackOrder",
    "PackedAdmission",
    "PackedDescriptor",
    "Support",
    "ViewDescriptor",
]
