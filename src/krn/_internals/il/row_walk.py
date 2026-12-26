"""What walking the rows of a loop takes on a device, and so what should walk each: a block, several, or threads.

The rules read the threads the device runs at once (`Target.thread_slots`) and its measured pace (`krn.hw.pace`). Their
numbers lost least against the best of up to 40 plans a row over seven GPUs (`tests/hardware/heuristics/choices.py`)."""

from math import isqrt

from ...facts.targets import Target
from ...hw.pace import Pace, at
from ..arithmetic import ceildiv
from ..constants import LINE_BYTES
from ..dataclass import value

CHUNK_WALK = 8
CORE_WALK = 16384
CUT_THREADS = 128
FOLD_FILL = 12
FOLD_SHARE = 8
FOLD_THREADS = 128
IN_FLIGHT = 8
LANE_WALK = 16
LONG_WALK = 256
MOST_THREADS = 512
NS_A_US = 1e3
REACH = 2**19
READ_THREADS = 256
ROUNDS = 4
SCAN_WALK = 11
TOTALS_SHARE = 8


def _power(number: int) -> int:
    """The least power of two that is at least `number`."""
    return 1 << (number - 1).bit_length()


def chunk_count(elements: int, threads: int, rows: int, target: Target) -> int:
    """The chunks that each of `rows` rows of `elements` can be cut into, 1 where it stays one block.

    They fill the device `ROUNDS` times, so that its units end together: 100 products of 100,000 values took an RTX 5080
    25 us with 3 chunks a row and 16 with 48 (2026-12-25). Each thread keeps `CHUNK_WALK` elements, or `CORE_WALK` where
    a block is one thread of a team."""
    alone = target.group_width == 1
    least, rounds = (CORE_WALK, 1) if alone else (CHUNK_WALK * threads, ROUNDS)
    return max(1, min(rounds * target.held(threads) // max(rows, 1), elements // least))


def device_time(pace: Pace, nbytes: int) -> float:
    """The nanoseconds that all units of a device take to move `nbytes` of its memory."""
    return nbytes / at(pace.device, max(1, nbytes))


def trip_time(pace: Pace) -> float:
    """The nanoseconds that a thread waits for memory on each trip of a loop."""
    return at(pace.read, REACH) / IN_FLIGHT


def fold_threads(target: Target, rows: int, elements: int, outputs: int, *, lone: bool) -> int:
    """The threads of a block whose row of `elements` takes folds that each make several values.

    outputs: the values that the shortest of them makes.
    lone: whether threads fold lines alone, so that one past `outputs` has no work (`Target.lone_bytes`).

    They are an eighth of what the device runs at once for each row, and at least `FOLD_THREADS`, while each walks
    `LANE_WALK` values. Lone folds take a thread for each output once that fills a twelfth of the device: before, more
    threads share the lines and end sooner. Attention in one line loses 7% so to the best of five widths on seven GPUs,
    over 10 to 3,000 queries, 70 to 2,000 keys and 8 to 64 features, each GPU left out of the choice of the numbers,
    and 24% with a thread for each output everywhere (2026-12-25)."""
    slots, rows = target.thread_slots, max(rows, 1)
    held = max(target.group_width, _power(outputs))
    if not lone or FOLD_FILL * rows * outputs < slots:
        held = max(held, _power(elements // LANE_WALK + 1) // 2)
    return min(MOST_THREADS, max(FOLD_THREADS, _power(max(1, slots // (FOLD_SHARE * rows)))), held)


@value
class RowWalk:
    """What a block does to walk a row whole, and what a cut of the row costs.

    moved: bytes it moves.
    once: bytes it moves where it holds the row, so that it loads it once.
    accesses: values it loads and stores.
    computed: operations it does, each fold of a value into a total among them.
    added: launches that a cut adds.
    again: whether it reads the row more than once.
    scans: true where it scans the row."""

    moved: int = 0
    once: int = 0
    accesses: int = 0
    computed: int = 0
    added: int = 0
    again: bool = False
    scans: bool = False

    def _even(self, target: Target, rows: int, elements: int) -> int:
        """As many pieces as each has values, which makes both walks short, where the device holds that many.

        A number near it that divides the row is better, since no read then needs a guard."""
        most = isqrt(elements) if self.added else elements // CHUNK_WALK
        wanted = max(1, min(ROUNDS * target.thread_slots // rows, most))
        even = (pieces for pieces in range(wanted // 2 + 1, 2 * wanted) if elements % pieces == 0)
        return min(even, key=lambda pieces: abs(pieces - wanted), default=wanted)

    def _launches(self, pace: Pace) -> float:
        """The nanoseconds that the launches a cut adds take."""
        return self.added * max(pace.launch, pace.queue) * NS_A_US

    def chunks(self, target: Target, rows: int, elements: int, threads: int) -> int:
        """The chunks of a row that blocks of `threads` take, which read few totals of one another.

        Each chunk of a row that is read again reads the total of every other, so those reads grow with the square of
        the chunks, and stay an eighth of the row's. Where it is only folded one block reads them, however many."""
        count = chunk_count(elements, threads, rows, target)
        return min(count, max(1, isqrt(elements // TOTALS_SHARE))) if self.again and not self.scans else count

    def cut(self, target: Target, rows: int, elements: int) -> tuple[int, int]:
        """The threads of a block, and the blocks that each of `rows` rows of `elements` takes on `target`."""
        lanes = target.block_lanes(CUT_THREADS)
        chunks = self.chunks(target, rows, elements, lanes)
        if self.shortened(target, rows, chunks):
            return lanes, chunks
        return target.block_lanes(self.threads(target, rows, elements)), 1

    def pieces(self, target: Target, rows: int, elements: int) -> int:
        """The pieces of a row beside its neighbours in memory, each for a thread, or 0 for a block a row.

        A block moves a line of memory for each value of a column. Threads share the lines with their neighbours, but
        each waits for memory every `IN_FLIGHT` values, or at each access where it holds the row. Pieces add launches,
        and read again for each. The cheapest of the three loses 9% to the best of nine plans on seven devices, one of
        them not used to choose the numbers, where a block for every column loses 120%: 3,000 sums of 10,000 halves
        took an RTX 5080 414 us in blocks and 19 in 100 pieces (2026-12-25)."""
        if target.group_width == 1:
            return 1
        pace, pieces = Pace.of(target.arch), self._even(target, rows, elements)
        step, full = trip_time(pace), rows / target.thread_slots
        lines = rows * self.accesses * LINE_BYTES
        walked = (elements / pieces + (pieces if self.added else 0)) * step * max(1, full * pieces)
        waits = IN_FLIGHT * self.accesses if self.added != 1 or self.again else elements
        alone = waits * step * max(1, full) + device_time(pace, rows * self.once)
        cut = walked + device_time(pace, rows * self.moved) + self._launches(pace)
        costs = {pieces: cut, 1: alone, 0: device_time(pace, lines)}
        return min(costs, key=costs.__getitem__)

    def shortened(self, target: Target, rows: int, chunks: int) -> bool:
        """Whether `chunks` blocks finish each of `rows` rows before one does, with the launches they add.

        One block takes as long as its unit needs to stream the bytes or to do the operations, whichever is longer. A
        softmax of 100,000 float32 values takes an RTX 5080 22 us in one block and 9 in chunks. A cut row that is read
        again comes from memory again, where a whole one stays in the cache, so rows that fill the units stay whole:
        100 of those softmaxes took it 113 us cut and 80 whole (2026-12-25)."""
        if chunks == 1 or target.group_width == 1 or not self.added:
            return chunks > 1
        if self.again and rows >= target.units:
            return False
        pace = Pace.of(target.arch)
        whole = max(self.moved / at(pace.unit, self.moved), self.computed * pace.work)
        return whole * (1 - 1 / chunks) > self._launches(pace)

    def threads(self, target: Target, rows: int, elements: int) -> int:
        """The threads of a block that holds a whole row, a power of two and at least a group.

        They are as many as the device runs at once for each row, rounded up, while a thread walks `LANE_WALK` to
        `LONG_WALK` values: 3,000 softmaxes of 300 halves took a Thor 17.5 us with 128 threads a row and 8.4 with 32,
        and an RTX 5080 3.5 and 2.5. A thread of a running sum walks about `SCAN_WALK`, however many the rows. A row
        that is read once streams as fast from `READ_THREADS`, which meet sooner than more do, once the rows outnumber
        the units. The rule loses 8% to the best width over six GPUs, and 10% on an Arc B70, on which its numbers were
        not chosen (2026-12-25)."""
        if self.scans:
            return min(target.scan_threads, max(target.group_width, _power(ceildiv(elements, SCAN_WALK))))
        most = MOST_THREADS if self.again or rows < target.units else READ_THREADS
        room = _power(max(target.thread_slots // max(rows, 1), 1))
        fewest, wanted = (_power(ceildiv(elements, walk)) for walk in (LONG_WALK, LANE_WALK))
        return min(most, max(target.group_width, fewest, min(wanted, room)))
