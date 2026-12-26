"""Check Flash SDPA after sparse gathers and FlashBias-style ALiBi augmentation."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from kbench.common import Common
from kbench.data import Data
from kbench.tensors import hold, to_numpy
from torch.nn.attention import SDPBackend, sdpa_kernel

from krn.la.sparse.build import csr_arrays
from tests.bench.common.py.torch_groups import indices

from ._torch import pack
from .common import reference
from .diagnose import verdict

FOLDER = Path(__file__).parent
WINDOWS = tuple(name for name in Common.load(FOLDER).problems if "window" in name)
LAYOUTS = Common.load(FOLDER).structures


def buckets(support, window, device="cuda"):
    """Group queries by the number of visible stored keys. Empty rows stay zero."""
    pattern = csr_arrays(support)
    rows = np.split(pattern.indices.astype(np.int64), pattern.indptr[1:-1])
    return _buckets(rows, window, device)


def packed_buckets(data):
    """Recover original positions from the same compressed buffers as efficient SDPA."""
    support = data.inputs[0]
    pattern, height, lengths, window = pack(data, support)
    keys, unit = indices(pattern, data.input_nnz)
    if height % unit:
        raise ValueError("A stored row block crosses a change in support")
    cols = keys.cpu().numpy().astype(np.int64)
    expanded = (cols[:, None] * unit + np.arange(unit)).reshape(-1)
    counts = np.tile(np.repeat(lengths, height // unit), len(support) // (height * len(lengths)))
    if counts.sum() != expanded.size:
        raise ValueError("Packed keys do not match the declared row lengths")
    rows = np.split(expanded, counts.cumsum()[:-1])
    logical = [row_keys for row_keys in rows for _ in range(unit)]
    for row, actual in zip(support, logical, strict=True):
        np.testing.assert_array_equal(actual, np.flatnonzero(row))
    return _buckets(logical, window, "cuda")


def _buckets(rows, window, device):
    groups = defaultdict(list)
    for row, index in enumerate(rows):
        keys = index[(index <= row) & ((index < 4) | (index > row - window))]
        if len(keys):
            groups[len(keys)].append((row, keys))
    for entries in groups.values():
        queries, columns = zip(*entries, strict=True)
        yield torch.tensor(queries, device=device), torch.as_tensor(np.stack(columns), device=device)


def augment(inputs, window):
    """Split j/128 so even BF16 retains all 1,024 original key positions."""
    if window != 128 or any(x.shape[1] != 100 for x in inputs):
        raise ValueError("This diagnostic requires width 100 and a 128-key window")
    query, keys, values = (F.pad(x, (0, 4)) for x in inputs)
    query[:, 100:102] = 20
    index = torch.arange(len(keys), device=keys.device)
    keys[:, 100] = index // window
    keys[:, 101] = (index % window).float() / window
    return query, keys, values


def attend(augmented, groups, backend):
    query, keys, values = augmented
    out = torch.zeros_like(query)
    with sdpa_kernel(backend):
        for rows, columns in groups:
            scores = F.scaled_dot_product_attention(
                query[rows, None, None, :], keys[columns][:, None], values[columns][:, None], scale=0.05
            )
            out[rows] = scores[:, 0, 0]
    return to_numpy(out[:, :100])


def audit(data):
    """Check every row on CPU after encoding coordinates at the input precision."""
    support, *arrays = data.inputs
    window = data.params["window"]
    expected = reference(support, *arrays, window=window)
    inputs = [hold(x, "cpu") for x in arrays]
    query, keys, values = (x.double() for x in augment(inputs, window))
    positions = torch.arange(len(keys), dtype=torch.float64) / window
    torch.testing.assert_close(keys[:, 100:102].sum(1), positions, rtol=0, atol=0)
    result = attend((query, keys, values), buckets(support, window, device="cpu"), SDPBackend.MATH)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    return float(np.max(np.abs(result - expected)))


def trial(data):
    _, *arrays = data.inputs
    window = data.params["window"]
    groups = list(packed_buckets(data))
    inputs = [hold(array, "cuda") for array in arrays]
    precise = attend(augment([x.double() for x in inputs], window), groups, SDPBackend.MATH)
    expected = data.expected
    if data.extent is not None or expected is None or expected.dtype != np.float64:
        raise ValueError("Full FP64 reference required")
    np.testing.assert_allclose(precise, expected, rtol=1e-10, atol=1e-12)
    facts = dict(groups=len(groups), fp64_max_error=float(np.abs(precise - expected).max()))
    try:
        output = attend(augment(inputs, window), groups, SDPBackend.FLASH_ATTENTION)
    except RuntimeError as error:
        return dict(**facts, status="unavailable", reason=str(error))
    error = np.abs(output.astype(np.float64) - expected)
    limit = data.tolerance.atol + data.tolerance.rtol * np.abs(expected)
    rounded = np.abs(expected.astype(output.dtype).astype(np.float64) - expected)
    facts["rounding_peak_fraction"] = float(np.max(rounded / limit))
    peak = float(np.max(error / limit))
    return dict(**facts, max_budget_fraction=peak if np.isfinite(peak) else None, **verdict(data, output))


def write(path: Path, seeds=(147103, 147115), problems=WINDOWS, layouts=("csr",)) -> None:
    """Check every output at width 100. Packing and grouping are untimed."""
    with path.open("x", buffering=1) as output:
        for name, seed, dtype in product(problems, seeds, ("float16", "bfloat16")):
            common = replace(Common.load(FOLDER, name), seed=seed)
            if common.check:
                common = replace(common, check=replace(common.check, max_whole_ops=None))
            for index in range(4):
                original = Data(common, "set:n=100", dtype, index)
                for layout in layouts:
                    data = original.reused()
                    if data is None:
                        raise ValueError("Logical input changed")
                    data.structure = layout
                    result = trial(data)
                    row = dict(
                        example=name,
                        seed=seed,
                        dtype=dtype,
                        index=index,
                        structure=layout,
                        device=torch.cuda.get_device_name(),
                        torch=torch.__version__,
                        input_sha256=data.checked_input_hash(),
                        storage_bytes=data.storage_bytes,
                        metadata_bytes=data.metadata_bytes,
                        atol=data.tolerance.atol,
                        rtol=data.tolerance.rtol,
                        **result,
                    )
                    output.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, nargs="+", required=True)
    parser.add_argument("--problem", choices=WINDOWS, nargs="+", default=WINDOWS)
    parser.add_argument("--layout", choices=LAYOUTS, nargs="+", default=LAYOUTS)
    args = parser.parse_args()
    write(args.output, args.seed, args.problem, args.layout)
