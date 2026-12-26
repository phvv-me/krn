from ...errors import CaptureError, Span


class StepError(CaptureError):
    """A program whose steps cannot follow each other as Python runs them.

    folds: whether the kernel reduces arrays between its loops, so that no single launch stands for it."""

    def __init__(self, span: Span, message: str, *, folds: bool = True) -> None:
        super().__init__(span, message)
        self.folds = folds
