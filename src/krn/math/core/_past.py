from ._base import fp, operation


@operation
def _past[F: fp](leading: F, value: F) -> F:
    """`value`, what a recurrence reached at a finite x, with a NaN replaced by the infinity on the side of
    `leading`."""
    return leading / 0.0 if value != value else value
