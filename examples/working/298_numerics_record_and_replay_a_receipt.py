"""Record what decided the bits of a row sum and a layer normalization, then replay them against the receipt, on
every device

`explain()` names the tree of each reduction the compiler builds, in closed form, and folding a row on the host in
that order gives the device's bits. `krn.record()` keeps, for each launch in its block, the kernel's source digest,
its target, its specialization, those trees and the digests of what it read and wrote, and no values. The receipt is
saved, read back, and `krn.replay` runs the same launches against it, all of them or one alone: equal inputs give the
recorded bits, and a changed input is named by the launch that read it. A receipt recorded on one device replays on
every other: there a kernel is built to fold each reduction in the recorded tree, on one thread, so a layer
normalization written as a kernel gives the recorded bits where the device's own order gives others.

Milestone: 5
Topics: record and replay, receipts, reduction trees, explain, bit reproduction
Needs: 210_numerics_sum_rows_with_explicit_accumulators
"""

import logging
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

import krn
from krn import T, block, kernel, math
from krn.la import normalize
from krn.trees import Tree

log = logging.getLogger("298_numerics_record_and_replay_a_receipt")
ROWS, COLS = 8, 4096


@kernel
def row_sums(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(4), slice(0, 4096)
    out[rows, 0:1] = x[rows, cols].sum(axis=1, keepdims=True)


@kernel
def layer_norm(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(4, 256)
    values = x[rows, cols]
    moved = values - values.mean(axis=1, keepdims=True)
    out[rows, cols] = moved / math.sqrt((moved * moved).mean(axis=1, keepdims=True) + 0.00001)


def model(x: np.ndarray, sums: np.ndarray, device: krn.host.Device) -> np.ndarray:
    with device:
        row_sums(x, sums)
        return normalize(krn.tensor(x), center=math.mean, scale=partial(math.rms, eps=1e-5)).numpy()


def main() -> None:
    x = np.random.default_rng(0).standard_normal((ROWS, COLS)).astype(np.float32)
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            sums = np.zeros((ROWS, 1), np.float32)
            (what, where, tree), *_ = row_sums.explain(x, sums).trees
            with krn.record() as receipt:
                normalized = model(x, sums, device)
            folded = [Tree.parse(tree).fold(list(row), lambda a, b: np.float32(a + b), np.float32(-0.0)) for row in x]
            assert np.array_equal(np.array(folded).view(np.uint32), sums[:, 0].view(np.uint32))
            log.info("%s %s at line %s is %s, and the host fold in that order gives its bits", level, what, where, tree)

            with tempfile.TemporaryDirectory() as folder:
                receipt.save(Path(folder) / "answer.receipt")
                read = krn.Receipt.load(Path(folder) / "answer.receipt")
            assert [launch.kernel for launch in read.launches] == [launch.kernel for launch in receipt.launches]
            assert read.launches[0].tree(what) == Tree.parse(tree)

            again = np.zeros_like(sums)
            with krn.replay(read) as replayed:
                repeated = model(x, again, device)
            assert not replayed.missing
            assert np.array_equal(again.view(np.uint32), sums.view(np.uint32))
            assert np.array_equal(repeated.view(np.uint32), normalized.view(np.uint32))
            log.info("%s %d launches replayed to the recorded bits", level, len(read.launches))

            with krn.replay(read) as part:
                row_sums(x, np.zeros_like(sums))
            assert [launch.kernel for launch in part.missing] == [launch.kernel for launch in read.launches[1:]]
            log.info(
                "%s one launch replayed alone, and %d recorded ones are named as missing", level, len(part.missing)
            )

            changed = x.copy()
            changed[3, 7] += 1.0
            try:
                with krn.replay(read):
                    model(changed, np.zeros_like(sums), device)
            except krn.ReplayMismatch as error:
                assert "launch 0 (row_sums" in str(error) and "read other bits" in str(error)
                log.info("%s a changed input is refused: %s", level, error)
            else:
                raise AssertionError("a replay with another input matched the receipt")

    narrow = np.ascontiguousarray(x[:, :256])
    for source in krn.devices():
        recorded = np.zeros_like(narrow)
        with source, krn.record() as receipt:
            layer_norm(narrow, recorded)
        for other in krn.devices():
            with other:
                own, again = np.zeros_like(narrow), np.zeros_like(narrow)
                layer_norm(narrow, own)
                with krn.replay(receipt):
                    layer_norm(narrow, again)
                assert np.array_equal(again.view(np.uint32), recorded.view(np.uint32))
                differ = int((own.view(np.uint32) != recorded.view(np.uint32)).sum())
                log.info(
                    "a layer normalization recorded on %s replays on %s to the recorded bits; that device's own order "
                    "differs in %d of %d values",
                    source.target.arch,
                    other.target.arch,
                    differ,
                    narrow.size,
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
