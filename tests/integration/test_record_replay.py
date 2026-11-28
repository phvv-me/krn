import os
from pathlib import Path

import numpy as np
import pytest

import krn
from krn import Matrix, block, kernel, math
from krn import types as T
from krn.trees import Blocks, Chain, Halving, Strides, Tree


@kernel
def row_sums(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 4096)
    out[rows, 0:1] = x[rows, cols].sum(axis=1, keepdims=True)


@kernel
def row_maxima(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 4096)
    out[rows, 0:1] = x[rows, cols].max(axis=1, keepdims=True)


@kernel
def layer_norm(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 256)
    values = x[rows, cols]
    moved = values - values.mean(axis=1, keepdims=True)
    out[rows, cols] = moved / math.sqrt((moved * moved).mean(axis=1, keepdims=True) + 0.00001)


CASES = {
    "a row sum": (row_sums, 4096, 1),
    "a row maximum": (row_maxima, 4096, 1),
    "a layer norm": (layer_norm, 256, 256),
}


def _bits(values: np.ndarray) -> np.ndarray:
    return values.view(np.uint32)


@pytest.mark.parametrize("case", CASES)
def test_a_receipt_of_any_device_replays_to_its_bits_on_every_device(case: str) -> None:
    run, cols, out_cols = CASES[case]
    x = np.random.default_rng(11).standard_normal((8, cols)).astype(np.float32)
    for source in krn.devices():
        recorded = np.zeros((8, out_cols), np.float32)
        with krn.record() as receipt:
            run[source](x, recorded)
        assert len(receipt.launches) == 1 and receipt.launches[0].target == source.target.arch
        for other in krn.devices():
            again = np.zeros_like(recorded)
            with krn.replay(receipt) as replayed:
                run[other](x, again)
            assert not replayed.missing
            assert np.array_equal(_bits(again), _bits(recorded)), f"{case} of {source} on {other}"


def test_the_host_fold_of_the_tree_explain_names_gives_the_devices_bits() -> None:
    x = np.random.default_rng(12).standard_normal((8, 4096)).astype(np.float32)
    for device in krn.devices():
        out = np.zeros((8, 1), np.float32)
        ((_, _, text),) = row_sums[device].explain(x, out).trees
        row_sums[device](x, out)
        folded = [Tree.parse(text).fold(list(row), lambda a, b: np.float32(a + b), np.float32(-0.0)) for row in x]
        assert np.array_equal(_bits(np.array(folded)), _bits(out[:, 0])), f"{text} on {device}"


def test_a_receipt_saves_and_loads_and_a_part_of_it_replays_alone(tmp_path) -> None:
    x = np.random.default_rng(13).standard_normal((8, 4096)).astype(np.float32)
    device = next(krn.devices())
    sums, maxima = np.zeros((8, 1), np.float32), np.zeros((8, 1), np.float32)
    with krn.record() as receipt:
        row_sums[device](x, sums)
        row_maxima[device](x, maxima)
    receipt.save(tmp_path / "answer.receipt")
    read = krn.Receipt.load(tmp_path / "answer.receipt")
    assert read.launches == receipt.launches
    with krn.replay(read) as part:
        row_maxima[device](x, np.zeros_like(maxima))
    assert [launch.kernel for launch in part.missing] == ["row_sums"]


def test_a_replay_names_the_launch_that_read_other_bits_or_is_not_recorded() -> None:
    x = np.random.default_rng(14).standard_normal((8, 4096)).astype(np.float32)
    device = next(krn.devices())
    with krn.record() as receipt:
        row_sums[device](x, np.zeros((8, 1), np.float32))
    changed = x.copy()
    changed[2, 5] += 1.0
    with (
        pytest.raises(krn.ReplayMismatch, match=r"launch 0 \(row_sums on .*\) read other bits .* in x"),
        krn.replay(receipt),
    ):
        row_sums[device](changed, np.zeros((8, 1), np.float32))
    with pytest.raises(krn.ReplayMismatch, match=r"row_maxima .* is not in the receipt"), krn.replay(receipt):
        row_maxima[device](x, np.zeros((8, 1), np.float32))


def test_a_tree_parses_back_from_its_text_and_refuses_another_text() -> None:
    tree = Strides(
        lanes=32, inner=Blocks(size=64, inner=Halving(count=64), outer=Chain(count=2)), outer=Halving(count=32)
    )
    assert str(tree) == "strides(32, blocks(64, halving(64), chain(2)), halving(32))"
    assert Tree.parse(str(tree)) == tree and tree.leaves == 4096
    with pytest.raises(ValueError, match="not a reduction tree"):
        Tree.parse("pairs(4)")


RECEIPTS = Path(__file__).with_name("receipts")
KEPT_SEED = 15


def _kept_input(cols: int) -> np.ndarray:
    return np.random.default_rng(KEPT_SEED).standard_normal((8, cols)).astype(np.float32)


@pytest.mark.skipif(
    not os.environ.get("KRN_RECEIPTS_WRITE"),
    reason="writes this machine's receipts into the folder KRN_RECEIPTS_WRITE names",
)
def test_write_the_receipts_of_this_machine() -> None:
    folder = Path(os.environ["KRN_RECEIPTS_WRITE"])
    folder.mkdir(parents=True, exist_ok=True)
    for name, (run, cols, out_cols) in CASES.items():
        for device in krn.devices():
            with krn.record() as receipt:
                run[device](_kept_input(cols), np.zeros((8, out_cols), np.float32))
            receipt.save(folder / f"{device.target.arch}-{name.replace(' ', '-')}.receipt")


def test_the_kept_receipts_of_every_machine_replay_here_in_another_process() -> None:
    kernels = {run.name: (run, cols, out_cols) for run, cols, out_cols in CASES.values()}
    kept = sorted(RECEIPTS.glob("*.receipt"))
    assert kept, f"{RECEIPTS} holds no receipt"
    for path in kept:
        receipt = krn.Receipt.load(path)
        run, cols, out_cols = kernels[receipt.launches[0].kernel]
        for device in krn.devices():
            with krn.replay(receipt) as replayed:
                run[device](_kept_input(cols), np.zeros((8, out_cols), np.float32))
            assert not replayed.missing, f"{path.name} on {device}"
