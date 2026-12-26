import numpy as np
import pytest

import krn
from krn import Blocks, Tensor, block, kernel, shared_array
from krn import types as T
from krn.errors import TargetError


@kernel
def turned(x: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    """Two panels of 4 by 4 squares, each transposed: a thread writes a column of its group's square and reads a row."""
    rank = T.i32(block.thread_rank())
    held = shared_array(T.f32, 2 * 16 * 4)
    for panel in range(2):
        for q in [q for q in range(4)]:
            held[(rank // 4 * 4 + q + panel * block.num_threads()) * 4 + rank % 4] = x[panel, rank, q]
    block.sync()
    for panel in range(2):
        for q in [q for q in range(4)]:
            out[panel, rank, q] = held[(rank + panel * block.num_threads()) * 4 + q]


def test_threads_that_write_columns_of_their_squares_run_in_whole_groups_and_a_partial_one_is_refused() -> None:
    x = np.arange(2 * 16 * 4, dtype=np.float32).reshape(2, 16, 4)
    want = x.reshape(2, 4, 4, 4).swapaxes(2, 3).reshape(x.shape)
    for device in krn.devices():
        given, out = krn.tensor(x, device=device), krn.tensor(np.zeros_like(x), device=device)
        turned[Blocks(1, threads=16)](given, out)
        np.testing.assert_array_equal(out.numpy(), want)
        with pytest.raises(TargetError, match="threads=14"):
            turned[Blocks(1, threads=14)](given, out)
