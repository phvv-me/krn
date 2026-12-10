import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Blocks, Matrix, T, block, kernel

ROWS, COLUMNS = 6, 512
HOST = {T.bf16: ml_dtypes.bfloat16, T.f16: np.float16, T.f32: np.float32}
RUN_OF_LOADS = "a run of loads as one vector"


@kernel
def run_sums(x, out: Matrix[T.f32], lanes: int, run: int) -> None:
    """Each lane's sum of its row of `x`, read in runs of `run` consecutive elements, a block a row."""
    row, lane = block.index().x, block.thread_rank()
    total = 0.0
    for column in range(lane * run, x.shape[1], lanes * run):
        for sub in range(run):
            total += x[row, column + sub].to(T.f32)
    out[row, lane] = total


def lane_sums(x: np.ndarray, lanes: int, run: int) -> np.ndarray:
    """The float64 matrix of shape (rows, lanes) that `run_sums` gives for `x`.

    Lane `l` sums the runs of `x` whose index is `l` modulo the lanes."""
    runs = x.astype(np.float64).reshape(x.shape[0], -1, run).sum(axis=2)
    return np.stack([runs[:, lane::lanes].sum(axis=1) for lane in range(lanes)], axis=1)


@pytest.mark.parametrize("start", [0, 1], ids=["row-on-its-storage", "row-one-element-in"])
@pytest.mark.parametrize("run", [2, 4, 8])
@pytest.mark.parametrize("dtype", list(HOST), ids=["bf16", "f16", "f32"])
def test_runs_of_consecutive_loads_sum_exactly_on_every_device(dtype, run, start) -> None:
    """A thread reads runs of `run` consecutive elements of each row.

    A row one element into its storage starts no run aligned, so a target that reads runs as vectors takes the loop
    as it was there."""
    whole = np.random.default_rng(run).integers(-8, 9, (ROWS, COLUMNS + 2)).astype(HOST[dtype])
    x = whole[:, start : start + COLUMNS]
    for device in krn.devices():
        lanes = device.target.block_lanes(8)
        out = krn.zeros((ROWS, lanes), dtype=T.f32, device=device)
        with device:
            run_sums(x, out, lanes, run, launch=Blocks(ROWS, threads=lanes))
        np.testing.assert_array_equal(out.numpy(), lane_sums(x, lanes, run), err_msg=str(device))


@pytest.mark.parametrize("run", [2, 4, 8])
def test_explain_names_the_runs_read_as_vectors_where_the_target_aligns_tensors_on_their_bytes(run) -> None:
    x = np.ones((ROWS, COLUMNS), dtype=ml_dtypes.bfloat16)
    for device in krn.devices():
        lanes = device.target.block_lanes(8)
        out = krn.zeros((ROWS, lanes), dtype=T.f32, device=device)
        with device:
            rows = run_sums.explain(x, out, lanes, run, launch=Blocks(ROWS, threads=lanes)).decisions
        named = any(RUN_OF_LOADS in " ".join(map(str, row)) for row in rows)
        assert named == (device.target.tensor_alignment >= 2 * run), (device, rows)
