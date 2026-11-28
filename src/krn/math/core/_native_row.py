from ._base import fp, intercepted_by_capture, operation


@operation
def _native_row[F: fp](x: F) -> F:
    """The printed row of the operation whose body calls it, on the operands it gets: a composed body keeps the native
    form below its bound through this, so it never calls its own operation."""
    intercepted_by_capture("krn.math._native_row")
