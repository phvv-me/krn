"""The rows of a matrix normalized, in float64: by the library's `function`, by a map and a transform (`by`, `then`) of
positive bounded inputs, which keep every transform defined, or over the `stored` entries of a sparse matrix."""

import numpy as np

from tests.bench.axis_operations.common import prepare as prepare
from tests.bench.axis_operations.common import reference as over_axis


def reference(x: np.ndarray, by: str = "", then: str = "", function: str = "", stored: bool = False) -> np.ndarray:
    if stored:
        return over_axis(np.where(x != 0, x, -np.inf), "softmax")
    if function:
        return over_axis(x, function)
    values = {"exp": np.exp, "square": np.square}[by](x.astype(np.float64))
    probabilities = values / values.sum(axis=-1, keepdims=True)
    if then == "identity":
        return probabilities
    return {"log": np.log, "sqrt": np.sqrt}[then](probabilities)
