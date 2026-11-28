"""Cooperative Groups, in the names of CUDA's `cooperative_groups`, written in the kernel language itself.

A group value says which threads take part in a collective, so `reduce` and the scans name their participants instead
of assuming the warp. The structs are small values whose methods delegate to `warp`, `block` and `grid`; capture reads
this file like `sparse.py` and inlines them, so one lowering serves every target.

    tile = cg.tiled_partition(cg.this_thread_block(), 8)
    total = tile.reduce(x[i], cg.plus)          # also cg.reduce(tile, x[i], cg.plus)

How each group lowers: a `Tile` of up to `warp.size()` lanes by shuffles over its segment of the warp; a `ThreadBlock`
by shuffles inside each warp and one slot per warp in shared memory (the block must be a whole number of warps);
`Coalesced`, `labeled_partition` and `binary_partition` by the active mask or `match_any` of the warp; `Grid` by the
grid barrier, which needs a cooperative launch; `Cluster` by the cluster barrier of sm_90a and later. A target that
cannot do one refuses it at capture, naming the reason and the architectures that can. A method that CUDA documents
for tiles only (`reduce`, the scans) is extended to blocks. `exclusive_scan` takes the identity of its operator and
gives rank 0 that value, so no operator inherits a zero it does not have.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import overload

from ...types import Integer, Scalar, u1, u32, u64
from ..kernel import kernel, static_assert
from ..memory import Vector
from ..records import Const, struct
from ..scopes import ffs, popc, shared_array
from . import block, cluster, grid, warp

BLOCK_THREADS = 1024  # the most threads a block holds, so its slots hold one value a warp
type Operator[T] = Callable[[T, T], T]
type PairOperator[T, U] = Callable[[T, U, T, U], tuple[T, U]]

# `Scalar` has no operators for the checkers, so each operator is an overload for the typed face and a plain body for
# capture, which reads the body and types it by the arguments.


@overload
def plus[T: Scalar](a: T, b: T) -> T: ...


@overload
def plus(a: int, b: int) -> int: ...


@overload
def plus(a: float, b: float) -> float: ...


@kernel
def plus(a, b):
    return a + b


@overload
def times[T: Scalar](a: T, b: T) -> T: ...


@overload
def times(a: int, b: int) -> int: ...


@overload
def times(a: float, b: float) -> float: ...


@kernel
def times(a, b):
    return a * b


@overload
def less[T: Scalar](a: T, b: T) -> T: ...


@overload
def less(a: int, b: int) -> int: ...


@overload
def less(a: float, b: float) -> float: ...


@kernel
def less(a, b):
    return min(a, b)


@overload
def greater[T: Scalar](a: T, b: T) -> T: ...


@overload
def greater(a: int, b: int) -> int: ...


@overload
def greater(a: float, b: float) -> float: ...


@kernel
def greater(a, b):
    return max(a, b)


@overload
def bit_and[T: Integer](a: T, b: T) -> T: ...


@overload
def bit_and(a: int, b: int) -> int: ...


@kernel
def bit_and(a, b):
    return a & b


@overload
def bit_or[T: Integer](a: T, b: T) -> T: ...


@overload
def bit_or(a: int, b: int) -> int: ...


@kernel
def bit_or(a, b):
    return a | b


@overload
def bit_xor[T: Integer](a: T, b: T) -> T: ...


@overload
def bit_xor(a: int, b: int) -> int: ...


@kernel
def bit_xor(a, b):
    return a ^ b


# Comparisons for the checkers, as the operators above: `Scalar` has none, so the arg reduction calls these.
@overload
def ranks_above[T: Scalar](a: T, b: T) -> bool: ...


@overload
def ranks_above(a: int, b: int) -> bool: ...


@kernel
def ranks_above(a, b):
    """Whether `a` beats `b` for argmax: a larger number, or a NaN over any number (NaN ranks above every number)."""
    return a > b or (a != a and b == b)


@overload
def ranks_equal[T: Scalar](a: T, b: T) -> bool: ...


@overload
def ranks_equal(a: int, b: int) -> bool: ...


@kernel
def ranks_equal(a, b):
    """Whether `a` and `b` tie for argmax: equal numbers, or two NaNs."""
    return a == b or (a != a and b != b)


@overload
def ranks_below[T: Scalar](a: T, b: T) -> bool: ...


@overload
def ranks_below(a: int, b: int) -> bool: ...


@kernel
def ranks_below(a, b):
    """Whether `a` beats `b` for argmin: a smaller number, or a NaN over any number, as numpy's argmin returns a NaN."""
    return a < b or (a != a and b == b)


@struct
class Group(ABC):
    """Threads participating in a collective: their membership (`size`, `thread_rank`) and the scope `sync` waits for.

    The scope belongs to the group, so a tile waits for its lanes, a block for every thread of the block, and a grid
    or cluster for its launch. Membership inside one warp is a lane mask (`Subgroup`); a block has none and refuses it.
    """

    @abstractmethod
    def size(self) -> u32: ...

    @abstractmethod
    def thread_rank(self) -> u32: ...

    @abstractmethod
    def sync(self) -> None: ...

    @overload
    def reduce[T: Scalar](self, x: T, op: Operator[T]) -> T: ...
    @overload
    def reduce[N: (int, float)](self, x: N, op: Operator[N]) -> N: ...
    def reduce(self, x, op):
        return self._reduce(x, op)

    @overload
    def inclusive_scan[T: Scalar](self, x: T, op: Operator[T]) -> T: ...
    @overload
    def inclusive_scan[N: (int, float)](self, x: N, op: Operator[N]) -> N: ...
    def inclusive_scan(self, x, op):
        return self._inclusive_scan(x, op)

    @overload
    def exclusive_scan[T: Scalar](self, x: T, op: Operator[T], identity: T | float) -> T: ...
    @overload
    def exclusive_scan[N: (int, float)](self, x: N, op: Operator[N], identity: N) -> N: ...
    def exclusive_scan(self, x, op, identity):
        """Rank zero receives `identity`, the neutral element of `op`: 0 for add, +inf for min, ~0 for and."""
        return self._exclusive_scan(x, op, identity)

    @abstractmethod
    def _reduce[T: Scalar](self, x: T, op: Operator[T]) -> T: ...

    @abstractmethod
    def _inclusive_scan[T: Scalar](self, x: T, op: Operator[T]) -> T: ...

    @abstractmethod
    def _exclusive_scan[T: Scalar](self, x: T, op: Operator[T], identity: T) -> T: ...

    def reverse_inclusive_scan[T: Scalar](self, x: T, op: Operator[T]) -> T:
        """Member i combines members i to the end, in order. A tile and a thread block have it; other groups refuse."""
        static_assert(
            False,
            "reverse_inclusive_scan is built for tiles and thread blocks: scan forward and index from the end",
        )
        return x


@struct
class ThreadBlock(Group):
    """`reduce` (`block.sum`) requires a multiple of the target warp size, at most 1024 threads; a launch of another
    size is refused. The scans accept a partial last warp."""

    def size(self) -> u32:
        return block.num_threads()

    def thread_rank(self) -> u32:
        return block.thread_rank()

    def sync(self) -> None:
        block.sync()

    def mask(self) -> u64:
        static_assert(
            False,
            "a thread block spans several warps, so it has no lane mask; partition a tile or a coalesced group instead",
        )
        return u64(0)

    def _reduce[T: Scalar](self, x: T, op: Operator[T]) -> T:
        x = tiled_partition(self, warp.size()).reduce(x, op)
        slots = shared_array(type(x), BLOCK_THREADS // warp.size())
        if warp.lane() == 0:
            slots[warp.index()] = x
        block.sync()
        x = slots[0]
        for w in range(1, self.size() // warp.size()):
            x = op(x, slots[w])
        block.sync()
        return x

    def host_reduce[T: Scalar](self, x: T, op: Operator[T]) -> T:
        """`reduce` on a host, whose one-lane warp leaves every thread alone: the 32 threads of a group run the halving
        butterfly through shared memory, lane `l` taking lane `l ^ k` for k = 16, 8, 4, 2, 1, and the group totals fold
        in group order. That is the tree `reduce` takes on a warp of 32 lanes, so the bits agree on every target."""
        rank = block.thread_rank()
        slots = shared_array(type(x), BLOCK_THREADS)
        slots[rank] = x
        block.sync()
        for distance in [16, 8, 4, 2, 1]:
            x = op(x, slots[rank ^ distance])
            block.sync()
            slots[rank] = x
            block.sync()
        total = slots[0]
        for group in range(1, self.size() // 32):
            total = op(total, slots[32 * group])
        block.sync()
        return total

    def _inclusive_scan[T: Scalar](self, x: T, op: Operator[T]) -> T:
        x = warp.scan_order(x)
        tile = tiled_partition(self, warp.size())
        dtype = type(x)
        slots = shared_array(dtype, BLOCK_THREADS // warp.size())
        x = tile.inclusive_scan(x, op)
        if warp.lane() == warp.size() - 1:
            slots[warp.index()] = x
        block.sync()
        if warp.index() > 0:
            carry = slots[0]
            for w in range(1, warp.index()):
                carry = op(carry, slots[w])
            x = op(carry, x)
        block.sync()
        return x

    def host_inclusive_scan[T: Scalar](self, x: T, op: Operator[T]) -> T:
        """`inclusive_scan` on a host, as `host_reduce`: each group of 32 threads scans through shared memory in the
        Hillis-Steele steps a warp's shuffles take, then each group composes the totals of the groups before it, in
        group order."""
        x = warp.scan_order(x)
        rank = block.thread_rank()
        lane = rank % 32
        slots = shared_array(type(x), BLOCK_THREADS)
        slots[rank] = x
        block.sync()
        for distance in [1, 2, 4, 8, 16]:
            if lane >= distance:
                x = op(slots[rank - distance], x)
            block.sync()
            slots[rank] = x
            block.sync()
        group = rank // 32
        if group > 0:
            carry = slots[31]
            for earlier in range(1, group):
                carry = op(carry, slots[32 * earlier + 31])
            x = op(carry, x)
        block.sync()
        return x

    def inclusive_scan_pair[T: Scalar, U: Scalar](self, x: T, u: U, op: PairOperator[T, U]) -> tuple[T, U]:
        """`inclusive_scan` over two values at once, by the same two levels: each warp scans its tile, then composes the
        totals of the warps before it."""
        x, u = warp.block_scan_order(x), warp.block_scan_order(u)
        tile = tiled_partition(self, warp.size())
        slots_x = shared_array(type(x), BLOCK_THREADS // warp.size())
        slots_u = shared_array(type(u), BLOCK_THREADS // warp.size())
        x, u = tile.inclusive_scan_pair(x, u, op)
        if warp.lane() == warp.size() - 1:
            slots_x[warp.index()] = x
            slots_u[warp.index()] = u
        block.sync()
        if warp.index() > 0:
            carry_x = slots_x[0]
            carry_u = slots_u[0]
            for w in range(1, warp.index()):
                carry_x, carry_u = op(carry_x, carry_u, slots_x[w], slots_u[w])
            x, u = op(carry_x, carry_u, x, u)
        block.sync()
        return x, u

    def _exclusive_scan[T: Scalar](self, x: T, op: Operator[T], identity: T) -> T:
        tile = tiled_partition(self, warp.size())
        slots = shared_array(type(x), BLOCK_THREADS // warp.size())
        total = tile.inclusive_scan(x, op)
        if warp.lane() == warp.size() - 1:
            slots[warp.index()] = total
        x = tile.shfl_up(total, 1)
        if warp.lane() == 0:
            x = identity
        block.sync()
        if warp.index() > 0:
            carry = slots[0]
            for w in range(1, warp.index()):
                carry = op(carry, slots[w])
            x = carry if warp.lane() == 0 else op(carry, x)
        block.sync()
        return x

    def reverse_inclusive_scan[T: Scalar](self, x: T, op: Operator[T]) -> T:
        """Each warp scans from its last thread down over the threads it has, which the last warp may have fewer of;
        then each warp combines the totals of the warps after it."""
        tile = tiled_partition(self, warp.size())
        dtype = type(x)
        warps = (self.size() + warp.size() - 1) // warp.size()
        slots = shared_array(dtype, BLOCK_THREADS // warp.size())
        valid = min(self.size() - warp.index() * warp.size(), warp.size())
        x = tile._reverse_scan(x, op, valid)
        if warp.lane() == 0:
            slots[warp.index()] = x
        block.sync()
        if warp.index() + 1 < warps:
            carry = slots[warp.index() + 1]
            for w in range(warp.index() + 2, warps):
                carry = op(carry, slots[w])
            x = op(x, carry)
        block.sync()
        return x


@struct
class Subgroup(Group):
    """A group inside one warp, identified by `mask()`: the lanes of the calling warp that are members.

    A block spans several warps, so it has no mask, and the partitions that name lanes take only subgroups.
    """

    @abstractmethod
    def mask(self) -> u64: ...

    @abstractmethod
    def shfl_up[T: Scalar](self, x: T, delta: int) -> T: ...

    def _exclusive_scan[T: Scalar](self, x: T, op: Operator[T], identity: T) -> T:
        x = self.shfl_up(self.inclusive_scan(x, op), 1)
        if self.thread_rank() == 0:
            x = identity
        return x


@struct
class Tile(Subgroup):
    """`tiled_partition(parent, lanes)`: aligned segments of `lanes` threads of a warp, ranked inside the segment."""

    parent: Group
    lanes: Const[int]

    def size(self) -> u32:
        return u32(self.lanes)

    def thread_rank(self) -> u32:
        return warp.lane() % self.lanes

    def meta_group_rank(self) -> u32:
        return self.parent.thread_rank() // self.lanes

    def meta_group_size(self) -> u32:
        return self.parent.size() // self.lanes

    def mask(self) -> u64:
        # a tile as wide as the warp is every lane, and its mask is a constant of the tile's width, which the SIMD-group
        # barrier of Apple requires; a narrower tile shifts its width to its base, a bit mask of the lane that is below
        # the warp size because tiles are powers of two, so the plain shift is in range
        return (
            u64((1 << self.lanes) - 1)
            if self.lanes == warp.size()
            else (u64(0xFFFFFFFFFFFFFFFF) >> (64 - self.lanes)) << int(warp.lane() & (warp.size() - self.lanes))
        )

    def sync(self) -> None:
        warp.sync(self.mask(), self.lanes)

    def shfl[T: Scalar](self, x: T, rank: int) -> T:
        return warp.shfl(x, rank, self.lanes, self.mask())

    def shfl_up[T: Scalar](self, x: T, delta: int) -> T:
        return warp.shfl_up(x, delta, self.lanes, self.mask())

    def shfl_down[T: Scalar](self, x: T, delta: int) -> T:
        return warp.shfl_down(x, delta, self.lanes, self.mask())

    def shfl_xor[T: Scalar](self, x: T, lane_mask: int) -> T:
        return warp.shfl_xor(x, lane_mask, self.lanes, self.mask())

    def any(self, predicate: u1 | bool) -> u1:
        return warp.any(predicate, self.mask())

    def all(self, predicate: u1 | bool) -> u1:
        return warp.all(predicate, self.mask())

    def ballot(self, predicate: u1 | bool) -> u64:
        return (warp.ballot(predicate, self.mask()) >> int(warp.lane() - self.thread_rank())) & (
            u64(0xFFFFFFFFFFFFFFFF) >> (64 - self.lanes)
        )

    def match_any[T: Scalar](self, x: T) -> u64:
        return (warp.match_any(x, self.mask()) >> int(warp.lane() - self.thread_rank())) & (
            u64(0xFFFFFFFFFFFFFFFF) >> (64 - self.lanes)
        )

    def _reduce[T: Scalar](self, x: T, op: Operator[T]) -> T:
        for offset in [self.lanes >> k for k in range(1, 7) if self.lanes >> k != 0]:
            x = op(x, self.shfl_xor(x, offset))
        return x

    def _inclusive_scan[T: Scalar](self, x: T, op: Operator[T]) -> T:
        x = warp.scan_order(x)
        for offset in [1 << k for k in range(6) if (1 << k) < self.lanes]:
            y = self.shfl_up(x, int(offset))
            if self.thread_rank() >= offset:
                x = op(y, x)
        return x

    def inclusive_scan_pair[T: Scalar, U: Scalar](self, x: T, u: U, op: PairOperator[T, U]) -> tuple[T, U]:
        """`inclusive_scan` over two values at once, for an operator on pairs such as an affine step (`x`, `u`) that
        composes with its left neighbour. A tuple cannot be shuffled, so each channel gets its own shuffle."""
        x = warp.scan_order(x)
        for offset in [1 << k for k in range(6) if (1 << k) < self.lanes]:
            left_x = self.shfl_up(x, int(offset))
            left_u = self.shfl_up(u, int(offset))
            if self.thread_rank() >= offset:
                x, u = op(left_x, left_u, x, u)
        return x, u

    def reverse_inclusive_scan[T: Scalar](self, x: T, op: Operator[T]) -> T:
        """Lane i combines lanes i to the end of the tile, in order: the scan of the tile read from its last lane."""
        return self._reverse_scan(x, op, u32(self.lanes))

    def _reverse_scan[T: Scalar](self, x: T, op: Operator[T], valid: u32 | int) -> T:
        """The reverse scan over the first `valid` lanes of the tile; lanes past them are never read."""
        x = warp.block_scan_order(x)
        for offset in [1 << k for k in range(6) if (1 << k) < self.lanes]:
            y = self.shfl_down(x, int(offset))
            if self.thread_rank() + int(offset) < valid:
                x = op(x, y)
        return x

    def argmax[T: Scalar](self, value: T, index: u32) -> tuple[T, u32]:
        """The largest `value` and the lowest `index` that holds it, over the tile. A NaN ranks above every number."""
        return self._arg_reduce(value, index, ranks_above)

    def argmin[T: Scalar](self, value: T, index: u32) -> tuple[T, u32]:
        """The smallest `value` and the lowest `index` that holds it, over the tile. A NaN ranks below every number."""
        return self._arg_reduce(value, index, ranks_below)

    def _arg_reduce[T: Scalar](self, value: T, index: u32, beats: Callable[[T, T], bool]) -> tuple[T, u32]:
        for offset in [self.lanes >> k for k in range(1, 7) if self.lanes >> k != 0]:
            other = self.shfl_xor(value, offset)
            other_index = self.shfl_xor(index, offset)
            if beats(other, value) or (ranks_equal(other, value) and other_index < index):
                value = other
                index = other_index
        return value, index


@struct
class Coalesced(Subgroup):
    """The threads of a warp that are together now (`coalesced_threads`) or share a label (`labeled_partition`).

    members: the absolute lane mask of the group; a rank counts the members below the calling lane.
    """

    members: u64

    def size(self) -> u32:
        return popc(self.members)

    def thread_rank(self) -> u32:
        return popc(self.members & warp.lanemask_lt())

    def mask(self) -> u64:
        return self.members

    def sync(self) -> None:
        warp.sync(self.members)

    def _lane(self, rank: u32) -> u32:
        m = self.members
        for _r in range(rank):
            m = m & (m - 1)
        return u32(ffs(m) - 1)

    def shfl[T: Scalar](self, x: T, rank: int) -> T:
        lane = warp.lane()
        if rank >= 0 and rank < int(self.size()):
            lane = self._lane(u32(rank))
        return warp.shfl(x, int(lane), warp.size(), self.members)

    def shfl_up[T: Scalar](self, x: T, delta: int) -> T:
        rank = self.thread_rank()
        source = rank
        if rank >= delta:
            source = rank - delta
        return self.shfl(x, int(source))

    def shfl_down[T: Scalar](self, x: T, delta: int) -> T:
        rank = self.thread_rank()
        source = rank
        if rank + delta < self.size():
            source = rank + delta
        return self.shfl(x, int(source))

    def any(self, predicate: u1 | bool) -> u1:
        return warp.any(predicate, self.members)

    def all(self, predicate: u1 | bool) -> u1:
        return warp.all(predicate, self.members)

    def _relative(self, absolute: u64) -> u64:
        result = u64(0)
        rank = u32(0)
        for lane in range(warp.size()):
            bit = u64(1) << lane
            if self.members & bit != 0:
                if absolute & bit != 0:
                    result = result | (u64(1) << int(rank))
                rank = rank + 1
        return result

    def ballot(self, predicate: u1 | bool) -> u64:
        absolute = warp.ballot(predicate, self.members)
        return self._relative(absolute)

    def match_any[T: Scalar](self, x: T) -> u64:
        absolute = warp.match_any(x, self.members)
        return self._relative(absolute)

    def _inclusive_scan[T: Scalar](self, x: T, op: Operator[T]) -> T:
        x = warp.block_scan_order(x)
        for k in range(6):
            offset = u32(1 << k)
            if offset < self.size():
                y = self.shfl_up(x, int(offset))
                if self.thread_rank() >= offset:
                    x = op(y, x)
        return x

    def _reduce[T: Scalar](self, x: T, op: Operator[T]) -> T:
        x = self.inclusive_scan(x, op)
        return self.shfl(x, int(self.size() - 1))


@struct
class Grid:
    """`this_grid()`: every thread of the launch. `sync` needs every block resident (a cooperative launch)."""

    def sync(self) -> None:
        grid.sync()

    def thread_rank(self) -> u64:
        return grid.thread_rank()

    def block_rank(self) -> u64:
        return u64(grid.block_rank())

    def num_threads(self) -> u64:
        return grid.num_threads()

    def num_blocks(self) -> u64:
        return u64(grid.num_blocks())

    def size(self) -> u64:
        return self.num_threads()


@struct
class Cluster:
    """`this_cluster()`: the blocks of a thread block cluster, on targets with `Feature.CLUSTERS`."""

    def sync(self) -> None:
        cluster.sync()

    def block_rank(self) -> u32:
        return cluster.block_rank()

    def num_blocks(self) -> u32:
        return cluster.num_blocks()


@kernel
def this_thread_block() -> ThreadBlock:
    return ThreadBlock()


@kernel
def this_grid() -> Grid:
    return Grid()


@kernel
def this_cluster() -> Cluster:
    return Cluster()


@kernel
def tiled_partition(parent: Group, lanes: int) -> Tile:
    static_assert(
        lanes > 0 and lanes & (lanes - 1) == 0 and lanes <= warp.size(),
        "tile size must be a capture-time power of two up to the target warp size; "
        "a larger tile needs shared memory, which this lowering does not use",
    )
    return Tile(parent, lanes)


@kernel
def coalesced_threads() -> Coalesced:
    members = warp.active_mask()
    return Coalesced(members)


@kernel
def labeled_partition[T: Scalar](parent: Subgroup, label: T) -> Coalesced:
    members = warp.match_any(label, parent.mask())
    return Coalesced(members)


@kernel
def binary_partition(parent: Subgroup, predicate: u1) -> Coalesced:
    members = warp.match_any(u32(predicate), parent.mask())
    return Coalesced(members)


@overload
def reduce[T: Scalar](group: Group, x: T, op: Operator[T]) -> T: ...


@overload
def reduce[N: (int, float)](group: Group, x: N, op: Operator[N]) -> N: ...


@kernel
def reduce(group, x, op):
    return group.reduce(x, op)


@kernel
def inclusive_scan[T: Scalar](group: Group, x: T, op: Operator[T]) -> T:
    return group.inclusive_scan(x, op)


@kernel
def exclusive_scan[T: Scalar](group: Group, x: T, op: Operator[T], identity: T) -> T:
    return group.exclusive_scan(x, op, identity)


# The warp kernels are the bodies of the operations `warp.sum`, `warp.exclusive_sum`, `warp.argmax` and `warp.argmin`,
# which capture expands at each call, so every target that has shuffles lowers them through the tree below unless a
# native row takes the call. `block.sum` is the only collective still composed through a table, `COMPOSED_COLLECTIVES`
# in capture, which inlines `block_sum` below.
@kernel
def warp_sum[T: Scalar](x: T) -> T:
    return tiled_partition(this_thread_block(), warp.size()).reduce(x, plus)


@kernel
def warp_exclusive_sum[T: Integer](x: T) -> T:
    return tiled_partition(this_thread_block(), warp.size()).exclusive_scan(x, plus, type(x)(0))


@kernel
def warp_argmax[T: Scalar](value: T, index: u32) -> tuple[T, u32]:
    return tiled_partition(this_thread_block(), warp.size()).argmax(value, index)


@kernel
def warp_argmin[T: Scalar](value: T, index: u32) -> tuple[T, u32]:
    return tiled_partition(this_thread_block(), warp.size()).argmin(value, index)


@kernel
def block_sum[T: Scalar](x: T) -> T:
    return this_thread_block().reduce(x, plus)


@kernel
def host_block_sum[T: Scalar](x: T) -> T:
    return this_thread_block().host_reduce(x, plus)


@kernel
def warp_row_scan_1[T: Scalar](x: T) -> T:
    """The inclusive sum over each run of 1 lane: the value itself. A row one element wide inside a warp register."""
    return tiled_partition(this_thread_block(), 1).inclusive_scan(x, plus)


@kernel
def warp_row_scan_2[T: Scalar](x: T) -> T:
    """The inclusive sum over each run of 2 consecutive lanes: one row of a tile that lies inside a warp register."""
    return tiled_partition(this_thread_block(), 2).inclusive_scan(x, plus)


@kernel
def warp_row_scan_4[T: Scalar](x: T) -> T:
    """The inclusive sum over each run of 4 consecutive lanes: one row of a tile that lies inside a warp register."""
    return tiled_partition(this_thread_block(), 4).inclusive_scan(x, plus)


@kernel
def warp_row_scan_8[T: Scalar](x: T) -> T:
    """The inclusive sum over each run of 8 consecutive lanes: one row of a tile that lies inside a warp register."""
    return tiled_partition(this_thread_block(), 8).inclusive_scan(x, plus)


@kernel
def warp_row_scan_16[T: Scalar](x: T) -> T:
    """The inclusive sum over each run of 16 consecutive lanes: one row of a tile that lies inside a warp register."""
    return tiled_partition(this_thread_block(), 16).inclusive_scan(x, plus)


@kernel
def warp_row_scan_32[T: Scalar](x: T) -> T:
    """The inclusive sum over the whole warp: one register of a row that spans registers, scanned across its lanes."""
    return tiled_partition(this_thread_block(), 32).inclusive_scan(x, plus)


@kernel
def warp_row_exclusive_1[T: Scalar](x: T) -> T:
    """The exclusive sum over each run of 1 lane: zero, the sum of nothing before it."""
    return tiled_partition(this_thread_block(), 1).exclusive_scan(x, plus, type(x)(0))


@kernel
def warp_row_exclusive_2[T: Scalar](x: T) -> T:
    """The exclusive sum over each run of 2 consecutive lanes: each lane sums the lanes before it in its run."""
    return tiled_partition(this_thread_block(), 2).exclusive_scan(x, plus, type(x)(0))


@kernel
def warp_row_exclusive_4[T: Scalar](x: T) -> T:
    """The exclusive sum over each run of 4 consecutive lanes: each lane sums the lanes before it in its run."""
    return tiled_partition(this_thread_block(), 4).exclusive_scan(x, plus, type(x)(0))


@kernel
def warp_row_exclusive_8[T: Scalar](x: T) -> T:
    """The exclusive sum over each run of 8 consecutive lanes: each lane sums the lanes before it in its run."""
    return tiled_partition(this_thread_block(), 8).exclusive_scan(x, plus, type(x)(0))


@kernel
def warp_row_exclusive_16[T: Scalar](x: T) -> T:
    """The exclusive sum over each run of 16 consecutive lanes: each lane sums the lanes before it in its run."""
    return tiled_partition(this_thread_block(), 16).exclusive_scan(x, plus, type(x)(0))


@kernel
def warp_row_exclusive_32[T: Scalar](x: T) -> T:
    """The exclusive sum over the whole warp: each lane sums the lanes before it."""
    return tiled_partition(this_thread_block(), 32).exclusive_scan(x, plus, type(x)(0))


@kernel
def warp_total[T: Scalar](x: T) -> T:
    """The value of the warp's last lane, given to every lane."""
    return tiled_partition(this_thread_block(), 32).shfl(x, 31)


@kernel
def warp_shift_in[T: Scalar](x: T, boundary: T) -> T:
    """Each lane takes the value of the lane before it, and lane zero takes `boundary`: the operand of an exclusive scan
    over a row that spans registers."""
    shifted = tiled_partition(this_thread_block(), 32).shfl_up(x, 1)
    if warp.lane() == 0:
        shifted = boundary
    return shifted


@kernel
def block_prod[T: Scalar](x: T) -> T:
    return this_thread_block().reduce(x, times)


@kernel
def block_max[T: Scalar](x: T) -> T:
    return this_thread_block().reduce(x, greater)


@kernel
def block_min[T: Scalar](x: T) -> T:
    return this_thread_block().reduce(x, less)


@kernel
def memcpy_async[T: Scalar](group: Group, dst: Vector[T], src: Vector[T], count: int) -> None:
    """Copy elements cooperatively; visibility is guaranteed after wait(group)."""
    rounds = (count + group.size() - 1) // group.size()
    k = u32(0)
    while k < rounds:
        i = group.thread_rank() + k * group.size()
        if i < count:
            dst[i] = src[i]
        k = k + 1


@kernel
def wait(group: Group) -> None:
    group.sync()


@kernel
def invoke_one[*Args](group: Group, fn: Callable[[*Args], None], *args: *Args) -> None:
    """Rank zero calls fn without communication inside it; lowered natively at capture."""
    if group.thread_rank() == 0:
        fn(*args)
