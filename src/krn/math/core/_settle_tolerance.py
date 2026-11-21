import numpy as np


def _settle_tolerance(dtype: type) -> float:
    """The relative width below which a secant step freezes: about a hundred machine epsilons of the dtype, far above
    the rounding of the values and close enough that the frozen zero is within the secant's own error."""
    return 100.0 * float(np.finfo(np.dtype(dtype).name).eps)
