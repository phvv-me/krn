import numpy as np


def _broadcast(*arrays, dtype: type) -> list[np.ndarray]:
    shaped = np.broadcast_arrays(*(np.asarray(a, dtype=dtype) for a in arrays))
    return [np.ravel(a) for a in shaped]
