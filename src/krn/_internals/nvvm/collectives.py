"""Prints the warp collectives and the block's counting barriers as NVVM intrinsics: shuffles, votes, reductions and the
warp sync. A shuffle moves the bit pattern of its value one 32-bit word at a time, so a float or a 64-bit value moves
exactly. Every collective names its lanes by the 32-bit mask, which the catalog spells as 64 bits.
"""

from typing import TYPE_CHECKING

from krn._internals.operation import register_lowers
from krn.compiler.dtypes import U1, Dtype, Kind
from krn.compiler.fold import fold
from krn.compiler.ir import Const, Expr, Intrinsic
from krn.errors import TargetError

from .coordinates import warp_lanes, warp_shift
from .dialect import AIR, NVVM, THREADGROUP_SPACE
from .function import Function
from .llvm_type import TARGET, ScalarType
from .reduce_tree import WORD_BYTES

if TYPE_CHECKING:
    from .scalars import Scalars

BLOCK_COUNT = (
    "@krn.block.count"  # the shared array of one int32 per warp, which a target without a counting barrier sums
)
PATTERNED = (Kind.FLOAT, Kind.COMPLEX)  # the kinds a shuffle moves as the integer of their bits
SHUFFLE_MODES = {"warp.shfl": "idx", "warp.shfl_up": "up", "warp.shfl_down": "down", "warp.shfl_xor": "bfly"}
VOTE_MODES = {"warp.all": "all", "warp.any": "any", "warp.eq": "uni"}
REDUCE_OPS = {
    "warp.reduce_add": "add",
    "warp.reduce_min": "min",
    "warp.reduce_max": "max",
    "warp.reduce_and": "and",
    "warp.reduce_or": "or",
    "warp.reduce_xor": "xor",
}
BLOCK_REDUCE_OPS = {"block.all": "and", "block.any": "or"}
BLOCK_VOTES = frozenset({"block.count", "block.all", "block.any"})  # the barriers that vote over a block's predicates
MATCH_ROWS = frozenset({"warp.match_any", "warp.match_all"})
MASK_BITS = 0xFFFFFFFF
NO_LOWERING = "the printer has no spelling for this collective"
OPEN_INSTEAD = "launch on a target whose printer spells the collective, or use the operation's other form"
COLLECTIVE_NAMES = frozenset(
    {
        *SHUFFLE_MODES,
        *VOTE_MODES,
        "warp.ballot",
        *REDUCE_OPS,
        *BLOCK_REDUCE_OPS,
        "block.count",
        "warp.sync",
        *MATCH_ROWS,
    }
)
register_lowers(NVVM.name, COLLECTIVE_NAMES.__contains__)
register_lowers(AIR.name, COLLECTIVE_NAMES.__contains__)


def block_warps(lanes: int, warp: int) -> int:
    """The warps of a block of `lanes` threads, a partial warp counting as one: the slots of `BLOCK_COUNT`."""
    return -(-lanes // warp)


class Collectives:
    """Prints the collectives of one function. Operands are printed by `scalars`, so an operand that computes is printed
    the same way as any other scalar, and each collective returns the SSA name of its result. `lanes` is the block's
    thread count, which sizes the warp slots of a count."""

    def __init__(self, function: Function, scalars: Scalars, lanes: int) -> None:
        self.function = function
        self.scalars = scalars
        self.lanes = lanes

    def value(self, expr: Intrinsic) -> str:
        name = expr.name
        if name in SHUFFLE_MODES:
            return self._shuffle(expr)
        if name in VOTE_MODES or name == "warp.ballot":
            return self._vote(expr)
        if name in REDUCE_OPS:
            return self._reduce(expr)
        if name == "block.count" or name in BLOCK_REDUCE_OPS:
            return self._block_count(expr)
        if name == "warp.sync":
            return self._warp_sync(expr)
        if name in MATCH_ROWS:
            return self._match(expr)
        raise TargetError(f"the {name} intrinsic", TARGET, NO_LOWERING, OPEN_INSTEAD, span=expr.span)

    def _shuffle(self, expr: Intrinsic) -> str:
        """Lane `second` reads the word of the lane it names: its own source lane, or the lane `second` below or above
        it, or the lane whose index is its own xor `second`. Each word is one shuffle, and the words are joined back."""
        operand, second, width, mask = expr.args
        mode = SHUFFLE_MODES[expr.name]
        word_mask, lane = self._word(mask), self._word(second)
        clamp = self._clamp(width, mode)
        moved = tuple(
            self.function.dialect.shuffle(
                self.function, mode, word_mask, word, lane, clamp, uniform=isinstance(second, Const)
            )
            for word in self._words(operand)
        )
        return self._from_words(moved, expr.dtype)

    def _clamp(self, width: Expr, mode: str) -> str:
        """The clamp operand of a shuffle, as CUDA's shuffle intrinsics encode it: the spare lanes of the warp above the
        segment's width in bits 8 and up, and the segment's last lane (31) below, which `up` does not take."""
        if isinstance(width, Const):
            return str(((warp_lanes(self.function) - int(width.value)) << 8) | (0 if mode == "up" else 31))
        spare = self.function.compute(f"sub i32 {warp_lanes(self.function)}, {self._word(width)}")
        shifted = self.function.compute(f"shl i32 {spare}, 8")
        return shifted if mode == "up" else self.function.compute(f"or i32 {shifted}, 31")

    def _vote(self, expr: Intrinsic) -> str:
        predicate, mask = expr.args
        word, flag = self._word(mask), self._predicate(predicate)
        if expr.name == "warp.ballot":
            return self._fit(self.function.dialect.vote(self.function, "ballot", word, flag), expr.dtype)
        return self.function.dialect.vote(self.function, VOTE_MODES[expr.name], word, flag)

    def _reduce(self, expr: Intrinsic) -> str:
        """A reduction over the lanes of `mask`: `redux.sync` takes the value, then the mask. A minimum or maximum of an
        unsigned value is the unsigned intrinsic."""
        operand, mask = expr.args
        op = REDUCE_OPS[expr.name]
        if op in ("min", "max") and expr.dtype.kind is Kind.UINT:
            op = f"u{op}"
        value = self.scalars.value(operand)
        if self.function.dialect.target.warp_size == 1:  # a one-lane warp reduces to the own value, on the host
            return value
        return self.function.invoke(f"llvm.nvvm.redux.sync.{op}", "i32", (("i32", value), ("i32", self._word(mask))))

    def _block_count(self, expr: Intrinsic) -> str:
        """`block.count` sums the predicate over the block. `block.all` and `block.any` reduce it with and and or, and
        their result is a bool, true when the reduced word is nonzero. A target without a counting barrier takes the
        same results from the count of the warps' slots: `all` is the count of every thread, and `any` a nonzero
        count."""
        (predicate,) = expr.args
        if self.function.dialect.counting_barrier:
            flag = self.function.compute(f"zext i1 {self._predicate(predicate)} to i32")
            if expr.name == "block.count":
                return self.function.invoke("llvm.nvvm.barrier0.popc", "i32", (("i32", flag),))
            total = self.function.invoke(f"llvm.nvvm.barrier0.{BLOCK_REDUCE_OPS[expr.name]}", "i32", (("i32", flag),))
            return self.function.compute(f"icmp ne i32 {total}, 0")
        count = self._counted_by_warps(self._predicate(predicate))
        if expr.name == "block.count":
            return count
        if expr.name == "block.any":
            return self.function.compute(f"icmp ne i32 {count}, 0")
        return self.function.compute(
            f"icmp eq i32 {count}, {self.scalars.coordinates.value('block.num_threads', None)}"
        )

    def _counted_by_warps(self, flag: str) -> str:
        """The block's count of `flag`, an i1, on a target whose barrier counts nothing. Each warp's ballot is counted
        by popcount, and the lane leading its warp stores the count in the warp's slot of `BLOCK_COUNT`. A barrier
        publishes the slots, every lane sums them in warp order, and a second barrier fences the slots' reuse by a
        later count."""
        f = self.function
        rank = self.scalars.coordinates.value("block.thread_rank", None)
        warp = f.compute(f"lshr i32 {rank}, {warp_shift(f)}")
        leads = f.compute(f"icmp eq i32 {f.compute(f'and i32 {rank}, {warp_lanes(f) - 1}')}, 0")
        mask = "1" if f.dialect.shared_arguments else "-1"  # the host's one-lane warp has only the default mask, 1
        count = f.invoke("llvm.ctpop.i32", "i32", (("i32", f.dialect.vote(f, "ballot", mask, flag)),))
        taken, merged = f.label("count.lead"), f.label("count.merged")
        f.emit(f"br i1 {leads}, label %{taken}, label %{merged}")
        f.open(taken)
        f.emit(f"store i32 {count}, {self._warp_slot(warp)}, align 4")
        f.emit(f"br label %{merged}")
        f.open(merged)
        f.barrier()
        total = f.compute(f"load i32, {self._warp_slot('0')}, align 4")
        for index in range(1, block_warps(self.lanes, warp_lanes(self.function))):
            word = f.compute(f"load i32, {self._warp_slot(str(index))}, align 4")
            total = f.compute(f"add i32 {total}, {word}")
        return self._across_barrier(total)

    def _across_barrier(self, value: str) -> str:
        """The barrier that fences the slots' reuse, and `value` after it. A host kernel splits its phases at barriers,
        so a value that crosses one lives in a local slot; the GPU dialects keep it in a register."""
        f = self.function
        if not f.dialect.shared_arguments:
            f.barrier()
            return value
        slot = f.generated("count.total")
        f.local(slot, "i32")
        f.store(slot, value)
        f.barrier()
        return f.load(slot)

    def _warp_slot(self, index: str) -> str:
        """The typed pointer to the warp slot at `index`, an i32 operand, of `BLOCK_COUNT`."""
        base = self.scalars.memory.shared.operand(BLOCK_COUNT)
        return self.function.dialect.element_pointer(
            self.function, THREADGROUP_SPACE, "i32", WORD_BYTES, base, index, "i32"
        )

    def _warp_sync(self, expr: Intrinsic) -> str:
        """`warp.sync` waits for the lanes of its mask; its width is not read, and it has no value. A target whose warp
        barrier covers the whole warp refuses a mask that names fewer lanes, so a tile narrower than the warp, whose
        mask is not a constant, has no barrier there."""
        mask, _ = expr.args
        mask = fold(mask)
        whole = isinstance(mask, Const) and int(mask.value) & MASK_BITS == MASK_BITS
        if self.function.dialect.full_warp_barrier and not whole:
            raise TargetError(
                "warp.sync",
                TARGET,
                "the SIMD-group barrier waits for every lane of the SIMD group, and this mask names fewer lanes",
                "sync a tile as wide as the SIMD group, or call block.sync() for a barrier over the whole block",
                span=expr.span,
            )
        self.function.dialect.warp_sync(self.function, self._word(mask))
        return "0"

    def _match(self, expr: Intrinsic) -> str:
        """`match.any` is the mask of the lanes holding the operand's bit pattern. `match.all` is the mask of every lane
        when they all hold it, and zero otherwise. A float matches by its bits, as on the device: zero and negative zero
        differ, and a NaN matches an identical NaN."""
        operand, mask = expr.args
        suffix = "i64" if operand.dtype.bits == 64 else "i32"
        value, word = self._pattern(operand, suffix), self._word(mask)
        if expr.name == "warp.match_any":
            lanes = self.function.invoke(f"llvm.nvvm.match.any.sync.{suffix}", "i32", (("i32", word), (suffix, value)))
        else:
            pair = self.function.invoke(
                f"llvm.nvvm.match.all.sync.{suffix}p", "{i32, i1}", (("i32", word), (suffix, value))
            )
            lanes = self.function.compute(f"extractvalue {{i32, i1}} {pair}, 0")
        return self.function.compute(f"zext i32 {lanes} to i64")

    def _pattern(self, expr: Expr, target: str) -> str:
        """The bit pattern of an operand as the integer type `target` that the match takes: a float contributes its
        bits, and a narrower integer or a bool is zero-extended, so equal patterns stay equal."""
        integer, pattern = self._integer(self.scalars.value(expr), expr.dtype)
        return pattern if integer == target else self.function.compute(f"zext {integer} {pattern} to {target}")

    def _word(self, expr: Expr) -> str:
        """An operand as an i32 word: a constant as its low 32 bits, a wider integer as its low word."""
        if isinstance(expr, Const):
            low = int(expr.value) & MASK_BITS
            return str(low - (1 << 32) if low >> 31 else low)
        value = self.scalars.value(expr)
        if expr.dtype.bits == 32:
            return value
        return self.function.compute(f"trunc {ScalarType.of(expr.dtype)} {value} to i32")

    def _predicate(self, expr: Expr) -> str:
        """An operand as an i1 predicate: a bool as it is, any other scalar as whether it is nonzero."""
        value = self.scalars.value(expr)
        if expr.dtype == U1:
            return value
        return self.function.compute(f"icmp ne {ScalarType.of(expr.dtype)} {value}, 0")

    def _words(self, expr: Expr) -> tuple[str, ...]:
        """The bit pattern of a scalar as 32-bit words, low word first: one word for a value of 32 bits or less, and one
        for each 32 bits of a wider one, so a c128 is four. A bool is the word 0 or 1."""
        dtype = expr.dtype
        value = self.scalars.value(expr)
        if dtype == U1:
            return (self.function.compute(f"zext i1 {value} to i32"),)
        integer, pattern = self._integer(value, dtype)
        if dtype.bits == 32:
            return (pattern,)
        if dtype.bits < 32:
            return (self.function.compute(f"zext {integer} {pattern} to i32"),)
        words = [self.function.compute(f"trunc {integer} {pattern} to i32")]
        for shift in range(32, dtype.bits, 32):
            high = self.function.compute(f"lshr {integer} {pattern}, {shift}")
            words.append(self.function.compute(f"trunc {integer} {high} to i32"))
        return tuple(words)

    def _from_words(self, words: tuple[str, ...], dtype: Dtype) -> str:
        """The scalar of a bit pattern given as its 32-bit words, the inverse of `_words`."""
        if dtype == U1:
            return self.function.compute(f"trunc i32 {words[0]} to i1")
        integer = f"i{dtype.bits}"
        if dtype.bits == 32:
            pattern = words[0]
        elif dtype.bits < 32:
            pattern = self.function.compute(f"trunc i32 {words[0]} to {integer}")
        else:
            pattern = self.function.compute(f"zext i32 {words[0]} to {integer}")
            for index, word in enumerate(words[1:], start=1):
                high = self.function.compute(f"zext i32 {word} to {integer}")
                shifted = self.function.compute(f"shl {integer} {high}, {32 * index}")
                pattern = self.function.compute(f"or {integer} {pattern}, {shifted}")
        if dtype.kind not in PATTERNED:
            return pattern
        return self.function.compute(f"bitcast {integer} {pattern} to {ScalarType.of(dtype)}")

    def _integer(self, value: str, dtype: Dtype) -> tuple[str, str]:
        """The integer of the scalar's width and its value: the bit pattern of a float or of a complex value's two
        parts, real part low, and any other value as it is."""
        if dtype.kind not in PATTERNED:
            return ScalarType.of(dtype), value
        integer = f"i{dtype.bits}"
        return integer, self.function.compute(f"bitcast {ScalarType.of(dtype)} {value} to {integer}")

    def _fit(self, word: str, dtype: Dtype) -> str:
        """A 32-bit result as the dtype it has: zero-extended when that dtype is 64 bits wide."""
        return self.function.compute(f"zext i32 {word} to i64") if dtype.bits == 64 else word
