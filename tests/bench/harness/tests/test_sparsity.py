from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kbench.common import Common
from kbench.data import Data
from kbench.minimize import reduce
from kbench.sparsity import MODES, block_pattern


@pytest.mark.parametrize("dtype", [None, "float16", "bfloat16"])
@pytest.mark.parametrize("mode", MODES)
def test_shared_operands_and_reference(mode: str, dtype: str | None):
    folder = Path(__file__).resolve().parents[2] / "S4_spmm"
    case = Common.load(folder)
    assert case.types_for("krn") == case.types_for("triton") == ("float16", "bfloat16")
    first = Data(replace(case, sparsity=mode), "small", dtype)
    other = Data(replace(case, sparsity="csr"), "small", dtype)
    for a, b in zip(first.inputs, other.inputs, strict=True):
        assert a.dtype.name == (dtype or "float32")
        np.testing.assert_array_equal(a, b)
    left, right = first.inputs
    assert first.input_nnz * 4 == first.input_elements == left.size
    np.testing.assert_array_equal(first.expected, left.astype(float) @ right.astype(float))
    assert "dense" not in MODES and len(set(MODES)) == 7


def test_no_partial_blocks():
    with pytest.raises(ValueError, match="multiples"):
        block_pattern(np.ones((16, 68)), 1, 0)


@pytest.mark.parametrize("dtype", [None, "float16", "bfloat16"])
@pytest.mark.parametrize("mode", MODES)
def test_shared_attention_inputs(mode: str, dtype: str | None):
    case = Common.load(Path(__file__).resolve().parents[2] / "S5_attn")
    assert case.types_for("krn") == case.types_for("triton") == ("float16", "bfloat16")
    data = Data(replace(case, sparsity=mode), "small", dtype)
    other = Data(replace(case, sparsity="csr"), "small", dtype)
    for a, b in zip(data.inputs, other.inputs, strict=True):
        assert a.dtype.name == (dtype or "float32")
        np.testing.assert_array_equal(a, b)
    support, q, k, v = data.inputs
    assert data.input_nnz * 4 == data.input_elements == support.size
    assert data.work.flop == 4 * data.input_nnz * q.shape[1]
    assert data.expected is not None
    for i in range(len(q)):
        keep = support[i] != 0
        weights = np.exp(k[keep].astype(float) @ q[i].astype(float) / np.sqrt(q.shape[1]))
        np.testing.assert_allclose(
            data.expected[i], np.average(v[keep].astype(float), axis=0, weights=weights), atol=1e-12
        )


@pytest.mark.parametrize(("folder", "complexity"), [("S4_spmm", None), ("S5_attn", 5)])
def test_a_packed_version_counts_only_the_kernel_it_writes(folder: str, complexity: int | None):
    """Attention counts its two callbacks, their factory, the entry and its window branch.

    The sparse product calls the library's, so it has no kernel to count."""
    source = reduce(Path(__file__).resolve().parents[2] / folder / "_krn.py")
    assert source.cyclomatic_kernel == source.cyclomatic_implementation == complexity
    assert "perf_counter_ns(" not in source.implementation
    assert ("attn" in source.kernel) == bool(complexity)


@pytest.mark.parametrize("folder", ["S1_vector_add", "S2_softmax"])
@pytest.mark.parametrize("width", [1, 10, 63, 64, 65, 100, 1025])
def test_partial_strips_share_inputs_and_oracle(folder: str, width: int):
    case = Common.load(Path(__file__).resolve().parents[2] / folder)
    size = f"set:{case.decade_axes[0]}={width}"
    first = Data(replace(case, sparsity="csr"), size, None)
    for mode in MODES[1:]:
        other = Data(replace(case, sparsity=mode), size, None)
        for a, b in zip(first.inputs, other.inputs, strict=True):
            np.testing.assert_array_equal(a, b)
    x = first.inputs[0]
    np.testing.assert_array_equal(np.count_nonzero(x, axis=-1), (width + 3) // 4)
    if x.ndim == 1:
        np.testing.assert_array_equal(first.expected, x.astype(float) + first.inputs[1])
    else:
        weights = np.where(x != 0, np.exp(x.astype(float)), 0.0)
        np.testing.assert_allclose(first.expected, weights / weights.sum(axis=1, keepdims=True), atol=1e-14)
