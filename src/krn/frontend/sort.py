"""Ordering keys by a bitonic network that sorts each key together with its index.

`bitonic_order` sorts up to `BLOCK` keys of u32 in one block of `BLOCK` threads, and writes the sorted keys and the
index each came from. `sort_row` takes any row: a row of at most `BLOCK` keys is one block, and a longer row runs the
same comparisons as a network over the whole padded row, one launch per step, so the pairs of different blocks meet in
global memory. Every element is ordered by its key and then by its index, so the order is total: equal keys keep the
order of their indices, lowest first, in both directions. That is the stable sort. `descending` sorts the keys from
largest to smallest, and the ties still keep the lowest index first.

The top-k of a row is the first k of its descending order, and a NaN takes its place in that order instead of failing
the row: +NaN is the largest key and -NaN the smallest, as their bit patterns order them.

An i32 maps to its key on the device by `signed_keys`: the sign bit flipped, so the unsigned order is the signed order.
A float32 maps to its total order on the host, through its bit pattern, since krn has no bit reinterpretation of a float
on the device.
"""

from typing import TYPE_CHECKING

import numpy as np

from krn.frontend.geometry import Blocks, Items
from krn.frontend.groups import block, thread
from krn.frontend.iteration import items
from krn.frontend.kernel import kernel
from krn.frontend.memory import Vector
from krn.frontend.records import Const
from krn.frontend.scopes import shared_array
from krn.types.numbers.integer import i32, u32

if TYPE_CHECKING:
    from krn.runtime.api import Device

BLOCK = 1024  # the keys of one block, and the threads that sort them: the kernel's literal 1024, 10 and 0xFFFFFFFF


@kernel
def bitonic_order(keys: Vector[u32], sorted_keys: Vector[u32], order: Vector[u32], descending: Const[int]) -> None:
    """The keys of one block in order, and the index each came from. `keys` holds at most BLOCK elements.

    Every step has all threads read their pair, synchronise, and write their own slot, so no thread writes an element
    another thread may still read. The branches are on the loop indices and on the thread, but every barrier is outside
    them, since the group must reach each one.
    """
    t = thread.index().x
    n = keys.shape[0]
    key_s = shared_array(u32, 1024)  # BLOCK: kernels read literals, not module names
    index_s = shared_array(u32, 1024)
    key = 0xFFFFFFFF  # the padding sorts last: it is the largest key, and its index is past every real one
    if t < n:
        key = keys[t]
        if descending != 0:
            key = key ^ 0xFFFFFFFF
    key_s[t] = key
    index_s[t] = t
    block.sync()
    for s in range(10):  # log2 of 1024, the stages of the network
        for r in range(10):
            active = r <= s
            distance = 1 << (s - r)
            partner = t ^ distance
            mine = key_s[t]
            mine_index = index_s[t]
            other = key_s[partner]
            other_index = index_s[partner]
            block.sync()
            lower = (t & distance) == 0
            ascending = (t & (1 << (s + 1))) == 0
            low = mine if lower else other
            high = other if lower else mine
            low_index = mine_index if lower else other_index
            high_index = other_index if lower else mine_index
            high_first = (high < low) or ((high == low) and (high_index < low_index))
            low_first = (low < high) or ((low == high) and (low_index < high_index))
            swap = active and (high_first if ascending else low_first)
            key_s[t] = other if swap else mine
            index_s[t] = other_index if swap else mine_index
            block.sync()
    if t < n:
        source = index_s[t]
        order[t] = source
        sorted_keys[t] = keys[source]


@kernel
def signed_keys(values: Vector[i32], keys: Vector[u32]) -> None:
    """The unsigned key of each i32: its bits with the sign bit flipped, so the unsigned order is the signed order."""
    for i in items(values.shape[0]):
        keys[i] = u32(values[i]) ^ 0x80000000


@kernel
def load_row(source: Vector[u32], keys: Vector[u32], indices: Vector[u32], length: u32, descending: Const[int]) -> None:
    """The network's input: the row's keys (complemented for a descending sort) and their indices, then padding."""
    for i in items(keys.shape[0]):
        t = u32(i)
        key = 0xFFFFFFFF  # the padding is the largest key, and its index is past every real one
        if t < length:
            key = source[t]
            if descending != 0:
                key = key ^ 0xFFFFFFFF
        keys[i] = key
        indices[i] = t


@kernel
def compare_exchange(keys: Vector[u32], indices: Vector[u32], distance: u32, size: u32) -> None:
    """One step of the network over the padded row: each pair t and t ^ distance, t the lower, is put in order by key
    and then by index, ascending where bit `size` of t is clear and descending where it is set."""
    for i in items(keys.shape[0]):
        t = u32(i)
        partner = t ^ distance
        if partner > t:
            mine = keys[t]
            mine_index = indices[t]
            other = keys[partner]
            other_index = indices[partner]
            other_first = (other < mine) or ((other == mine) and (other_index < mine_index))
            mine_first = (mine < other) or ((mine == other) and (mine_index < other_index))
            swap = other_first if (t & size) == 0 else mine_first
            if swap:
                keys[t] = other
                keys[partner] = mine
                indices[t] = other_index
                indices[partner] = mine_index


@kernel
def gather_row(keys: Vector[u32], order: Vector[u32], sorted_keys: Vector[u32]) -> None:
    for i in items(order.shape[0]):
        sorted_keys[i] = keys[order[i]]


def sort_row(device: Device, keys: np.ndarray, *, descending: bool) -> tuple[np.ndarray, np.ndarray]:
    """The order that sorts a row of u32 keys stably by value, and the keys in that order, on `device`.

    A row of at most BLOCK keys is one block. A longer row runs the same comparisons as a network over the whole row,
    padded to a power of two, one launch per step, so the pairs of different blocks meet in global memory.
    """
    n = keys.size
    if n <= BLOCK:
        order = np.zeros(n, np.uint32)
        sorted_keys = np.zeros(n, np.uint32)
        bitonic_order[device](keys, sorted_keys, order, int(descending), launch=Blocks(1, threads=BLOCK))
        return order, sorted_keys
    padded = 1 << (n - 1).bit_length()
    work_keys = np.zeros(padded, np.uint32)
    work_indices = np.zeros(padded, np.uint32)
    load_row[device](keys, work_keys, work_indices, n, int(descending), launch=Items(padded))
    size = 2
    while size <= padded:
        distance = size // 2
        while distance:
            compare_exchange[device](work_keys, work_indices, distance, size, launch=Items(padded))
            distance //= 2
        size *= 2
    order = work_indices[:n].copy()
    sorted_keys = np.zeros(n, np.uint32)
    gather_row[device](keys, order, sorted_keys, launch=Items(n))
    return order, sorted_keys
