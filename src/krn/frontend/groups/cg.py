from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import overload

from ...types import Integer, Ordered, Scalar, cfp, u32, u64
from ..kernel import kernel, static_assert
from ..records import struct
from ..scopes import shared_array
from . import block, warp

BLOCK_THREADS = 1024
type Operator[T] = Callable[[T, T], T]


@overload
def plus[T: Scalar](a: T, b: T) -> T: ...


@overload
def plus(a: int, b: int) -> int: ...


@overload
def plus(a: float, b: float) -> float: ...


@kernel
def plus[T: (Ordered, cfp, int, float)](a: T, b: T) -> T:
    return a + b


@overload
def times[T: Scalar](a: T, b: T) -> T: ...


@overload
def times(a: int, b: int) -> int: ...


@overload
def times(a: float, b: float) -> float: ...


@kernel
def times[T: (Ordered, cfp, int, float)](a: T, b: T) -> T:
    return a * b


@overload
def less[T: Scalar](a: T, b: T) -> T: ...


@overload
def less(a: int, b: int) -> int: ...


@overload
def less(a: float, b: float) -> float: ...


@kernel
def less[T: (Ordered, int, float)](a: T, b: T) -> T:
    return min(a, b)


@overload
def greater[T: Scalar](a: T, b: T) -> T: ...


@overload
def greater(a: int, b: int) -> int: ...


@overload
def greater(a: float, b: float) -> float: ...


@kernel
def greater[T: (Ordered, int, float)](a: T, b: T) -> T:
    return max(a, b)


@overload
def bit_or[T: Integer](a: T, b: T) -> T: ...


@overload
def bit_or(a: int, b: int) -> int: ...


@kernel
def bit_or[T: (Integer, int)](a: T, b: T) -> T:
    return a | b


@struct
class Group(ABC):
    """Threads participating in a collective: their membership (`size`, `thread_rank`) and the scope `sync` waits
    for."""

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
        in group order."""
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


@struct
class Tile(Group):
    """`tiled_partition(parent, lanes)`: aligned segments of `lanes` threads of a warp, ranked inside the segment."""

    parent: Group
    lanes: int

    def size(self) -> u32:
        return u32(self.lanes)

    def thread_rank(self) -> u32:
        return warp.lane() % self.lanes

    def mask(self) -> u64:
        return (
            u64((1 << self.lanes) - 1)
            if self.lanes == warp.size()
            else (u64(0xFFFFFFFFFFFFFFFF) >> (64 - self.lanes)) << int(warp.lane() & (warp.size() - self.lanes))
        )

    def sync(self) -> None:
        warp.sync(self.mask(), self.lanes)

    def shfl_up[T: Scalar](self, x: T, delta: int) -> T:
        return warp.shfl_up(x, delta, self.lanes, self.mask())

    def shfl_xor[T: Scalar](self, x: T, lane_mask: int) -> T:
        return warp.shfl_xor(x, lane_mask, self.lanes, self.mask())

    def _reduce[T: Scalar](self, x: T, op: Operator[T]) -> T:
        for offset in [self.lanes >> k for k in range(1, 7) if self.lanes >> k != 0]:
            x = op(x, self.shfl_xor(x, offset))
        return x

    def _exclusive_scan[T: Scalar](self, x: T, op: Operator[T], identity: T) -> T:
        x = self.shfl_up(self.inclusive_scan(x, op), 1)
        if self.thread_rank() == 0:
            x = identity
        return x

    def _inclusive_scan[T: Scalar](self, x: T, op: Operator[T]) -> T:
        x = warp.scan_order(x)
        for offset in [1 << k for k in range(6) if (1 << k) < self.lanes]:
            y = self.shfl_up(x, int(offset))
            if self.thread_rank() >= offset:
                x = op(y, x)
        return x


@kernel
def this_thread_block() -> ThreadBlock:
    return ThreadBlock()


@kernel
def tiled_partition(parent: Group, lanes: int) -> Tile:
    static_assert(
        lanes > 0 and lanes & (lanes - 1) == 0 and lanes <= warp.size(),
        "tile size must be a capture-time power of two up to the target warp size; "
        "a larger tile needs shared memory, which this lowering does not use",
    )
    return Tile(parent, lanes)


@kernel
def warp_sum[T: Scalar](x: T) -> T:
    return tiled_partition(this_thread_block(), warp.size()).reduce(x, plus)


@kernel
def block_sum[T: Scalar](x: T) -> T:
    return this_thread_block().reduce(x, plus)


@kernel
def host_block_sum[T: Scalar](x: T) -> T:
    return this_thread_block().host_reduce(x, plus)


@kernel
def block_prod[T: Scalar](x: T) -> T:
    return this_thread_block().reduce(x, times)


@kernel
def block_max[T: Scalar](x: T) -> T:
    return this_thread_block().reduce(x, greater)


@kernel
def block_min[T: Scalar](x: T) -> T:
    return this_thread_block().reduce(x, less)
