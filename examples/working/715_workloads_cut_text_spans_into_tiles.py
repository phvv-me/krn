"""Cut text spans into tiles: a thread counts each span's tiles, a warp cuts each span, a thread places the slots

Three steps on structs of arrays. `count` gives each span a thread and records how many tiles it needs, `split` gives
each span a warp whose lanes stride over the span's tiles and writes their starts, ends and documents, and `place` gives
each span a thread again to find where its first tile slot begins in the output. The scan that turns the counts into
the first slot of each span is NumPy here, uploaded before `split` reads it: krn exposes no array scan yet, and the
three-launch device scan of 440 is the one that should replace it. The example spells by hand what the language does
not give yet: a warp to an item (`grid.thread_rank() // warp.size()` and `warp.lane()`), ceiling division on unsigned
integers because signed `//` is refused, and `min(a, b)` as a conditional expression. `count` and `place` infer their
launch from `items(n)`, while `split` keeps `launch=Items(n * size)` because one warp per span is part of its algorithm.
Every tile of the device result must equal the tile written out one span at a time by NumPy, bit for bit.

Milestone: 9
Topics: structs of arrays, warp per item, real application
Needs: 440_threads_scan_and_compact_tile_block_and_array, 425_threads_exchange_values_between_warp_lanes
"""

import logging

import numpy as np

import krn
from krn import Items, Vector, grid, items, kernel, struct, warp
from krn import types as T

log = logging.getLogger("715_workloads_cut_text_spans_into_tiles")


@struct
class Spans:
    starts: Vector[T.u32]
    ends: Vector[T.u32]

    def length(self, document: T.u32) -> T.u32:
        return self.ends[document] - self.starts[document]


@struct
class Cuts:
    starts: Vector[T.u32]
    ends: Vector[T.u32]
    documents: Vector[T.u32]
    bases: Vector[T.u32]
    tile_bytes: T.u32

    def needed(self, spans: Spans, document: T.u32) -> T.u32:
        """How many tiles `document` needs: the ceiling of its length over the tile."""
        return (spans.length(document) + self.tile_bytes - 1) // self.tile_bytes


@kernel
def count(spans: Spans, cuts: Cuts, counts: Vector[T.u32]) -> None:
    """A thread to a span: how many tiles it needs."""
    for document in items(counts.shape[0]):
        counts[document] = cuts.needed(spans, T.u32(document))


@kernel
def split(spans: Spans, cuts: Cuts) -> None:
    """A warp to a span and a lane to a tile: a long span costs no serial chain."""
    document = T.u32(grid.thread_rank() // warp.size())
    if document + 1 < cuts.bases.shape[0]:
        base = cuts.bases[document]
        total = cuts.bases[document + 1] - base
        for index in range(warp.lane(), total, warp.size()):
            start = spans.starts[document] + index * cuts.tile_bytes
            end = start + cuts.tile_bytes
            cuts.starts[base + index] = start
            cuts.ends[base + index] = end if end < spans.ends[document] else spans.ends[document]
            cuts.documents[base + index] = document


@kernel
def place(cuts: Cuts, offsets: Vector[T.u32], stride: T.u32, limit: T.u32, out: Vector[T.u32]) -> None:
    """Where each span's first tile slot begins in the output, kept within `limit`."""
    for document in items(out.shape[0]):
        where = offsets[cuts.bases[document] * stride]
        out[document] = where if where < limit else limit


def expected(starts: np.ndarray, ends: np.ndarray, tile_bytes: int) -> tuple[np.ndarray, ...]:
    """The tiles by their definition, one span at a time."""
    counts = -(-(ends.astype(np.int64) - starts) // tile_bytes)  # signed, or the negation of an unsigned length wraps
    first = np.concatenate([[0], np.cumsum(counts)])
    documents = np.repeat(np.arange(len(starts)), counts)
    index = np.arange(first[-1]) - first[documents]
    tile_starts = starts[documents] + index * tile_bytes
    return counts, first, tile_starts, np.minimum(tile_starts + tile_bytes, ends[documents]), documents


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(3)
    n, tile_bytes = 37, 4096
    lengths = rng.integers(0, 20000, n).astype(np.uint32)
    lengths[::7] = 0  # empty spans own no tile
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.uint32)
    ends = starts + lengths
    counts_want, bases_want, starts_want, ends_want, documents_want = expected(starts, ends, tile_bytes)
    bases_host = bases_want.astype(np.uint32)  # the scan, on the host, uploaded before split reads it

    spans = Spans(krn.tensor(starts), krn.tensor(ends))
    counts = np.zeros(n, np.uint32)
    slots = int(bases_want[-1])
    cuts = Cuts(
        krn.tensor(np.zeros(slots, np.uint32)),
        krn.tensor(np.zeros(slots, np.uint32)),
        krn.tensor(np.zeros(slots, np.uint32)),
        krn.tensor(bases_host),
        T.u32(tile_bytes),
    )

    count[device](spans, cuts, counts)
    np.testing.assert_array_equal(counts, counts_want)

    split[device](spans, cuts, launch=Items(n * device.target.warp_size))
    for name, want in (("starts", starts_want), ("ends", ends_want), ("documents", documents_want)):
        np.testing.assert_array_equal(getattr(cuts, name).numpy(), want, err_msg=name)

    offsets_host = np.arange(slots * 3 + 1, dtype=np.uint32) * 5
    out = np.zeros(n, np.uint32)
    place[device](cuts, offsets_host, 3, 300, out)
    np.testing.assert_array_equal(out, np.minimum(offsets_host[bases_want[:-1] * 3], 300))
    log.info(
        "%s %d spans cut into %d tiles of %d bytes; the device agrees with numpy tile for tile",
        level,
        n,
        slots,
        tile_bytes,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
