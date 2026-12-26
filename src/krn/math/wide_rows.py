from ..types.numbers.floating import fp
from .core.functions import _erfc_corrected, _log_ndtr


def ndtr[F: fp](x: F) -> F:
    """ndtr in float64, with the float64 splitter and rounding of 1 / sqrt(2) (see `normal._erfc_corrected`)."""
    return 0.5 * _erfc_corrected(-x, 134217729.0, -4.8336466567264565e-17)


def log_ndtr[F: fp](x: F) -> F:
    """log_ndtr in float64, with the float64 splitter and rounding of 1 / sqrt(2) (see `normal._log_ndtr`)."""
    return _log_ndtr(x, 134217729.0, -4.8336466567264565e-17)


def gelu[F: fp](x: F) -> F:
    """X * Phi(x) in float64, with the float64 splitter and rounding of 1 / sqrt(2) (see `normal._erfc_corrected`)."""
    return 0.5 * x * _erfc_corrected(-x, 134217729.0, -4.8336466567264565e-17)
