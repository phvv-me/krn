"""Positive bounded inputs keep every transform defined, including logarithms."""

import numpy as np


def reference(x: np.ndarray, by: str, then: str) -> np.ndarray:
    values = {"exp": np.exp, "square": np.square}[by](x.astype(np.float64))
    probabilities = values / values.sum(axis=-1, keepdims=True)
    if then == "identity":
        return probabilities
    return {"log": np.log, "sqrt": np.sqrt}[then](probabilities)
