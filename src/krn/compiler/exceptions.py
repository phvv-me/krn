from ..errors import CaptureError, Span
from .dtypes import Dtype


class NeedsConstant(CaptureError):
    """A value that reads plain int entry arguments reached a place that needs a constant."""

    def __init__(self, error: CaptureError, entries: tuple[str, ...]) -> None:
        super().__init__(error.span, error.message)
        self.entries = entries


class LocalType(Exception):
    """A literal local read before its first typed value, which starts the capture again.

    It then has that type. It is not a CaptureError, so no refusal along the way catches it."""

    def __init__(self, site: Span, dtype: Dtype) -> None:
        super().__init__(f"{site}: {dtype}")
        self.site, self.dtype = site, dtype


class ReturnedDtype(Exception):
    """The first typed store to a returned array, which starts the capture again.

    It then has that type. It is not a CaptureError, so no refusal along the way catches it."""

    def __init__(self, name: str, dtype: Dtype) -> None:
        super().__init__(f"{name}: {dtype}")
        self.name, self.dtype = name, dtype
