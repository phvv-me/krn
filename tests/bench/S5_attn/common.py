from dataclasses import replace

import numpy as np


def charge(data):
    """Count logical QK and PV work only for admitted pairs."""
    support, q, k, v = data.inputs
    window = data.params.get("window", 0)
    count = data.input_nnz
    if window:
        row, key = np.nonzero(support)
        distance = row - key
        count = int(np.count_nonzero((distance >= 0) & ((key < 4) | (distance < window))))
    traffic = data.storage_bytes + 2 * q.nbytes + k.nbytes + v.nbytes
    data.work = replace(data.work, bytes=traffic, flop=4 * count * q.shape[1])
    return window


def reference(support, *inputs, window=0, rows=slice(None)):
    """Use original query positions even when the harness checks a subset."""
    q, k, v = inputs
    logits = (q[rows].astype(np.float64) @ k.astype(np.float64).T) / np.sqrt(q.shape[1])
    keep = support[rows] != 0
    if window:
        query = np.arange(len(q))[rows, None]
        key = np.arange(len(k))
        keep &= (key <= query) & ((key < 4) | (key > query - window))
        logits = logits / 2 - (query - key) / window
    logits[~keep] = -np.inf
    peak = logits.max(axis=1, keepdims=True)
    weights = np.exp(logits - np.where(np.isfinite(peak), peak, 0.0))
    mass = weights.sum(axis=1, keepdims=True)
    return (weights / np.where(mass > 0, mass, 1.0)) @ v.astype(np.float64)
