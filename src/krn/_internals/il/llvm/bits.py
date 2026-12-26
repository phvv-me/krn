from collections.abc import Sequence

from ....compiler.dtypes import Dtype, Kind
from ....errors import Span, TargetError
from .family import Family
from .llvm_type import TARGET, ScalarType
from .operand import Operand

ALL_ONES = "-1"
BIT_OPERATIONS = frozenset({"popcount", "leading_zeros", "first_set", "reverse_bits"})
NO_LOWERING = "the NVVM printer has no lowering for this bit row yet"
NO_TABLE = "`lop3` needs its truth table as a capture-time integer, which the printer reads as its minterms"


class BitFields(Family):
    """Prints the `bits.` rows and the operations on a whole bit pattern."""

    names = frozenset({"bits", *BIT_OPERATIONS})

    @staticmethod
    def _table(operand: Operand, span: Span | None) -> int:
        if not isinstance(operand.constant, int):
            raise TargetError("bits.lop3", TARGET, NO_TABLE, "pass the table as an integer literal", span=span)
        return operand.constant

    def _bfe(self, dtype: Dtype, x: str, pos: str, length: str) -> str:
        """The field of `length` bits from bit `pos`."""
        llvm_type, bits, signed = ScalarType.of(dtype), dtype.bits, dtype.kind is Kind.SINT
        position, in_range = self._position(pos, bits)
        shift = self._count(self._emit(f"select i1 {in_range}, i32 {position}, i32 {bits - 1}"), llvm_type)
        if signed:
            high = self._emit(f"ashr {llvm_type} {x}, {shift}")
        else:
            shifted = self._emit(f"lshr {llvm_type} {x}, {shift}")
            high = self._emit(f"select i1 {in_range}, {llvm_type} {shifted}, {llvm_type} 0")
        _, empty, room = self._length(length, bits)
        amount = self._count(room, llvm_type)
        raised = self._emit(f"shl {llvm_type} {high}, {amount}")
        lowered = self._emit(f"{'ashr' if signed else 'lshr'} {llvm_type} {raised}, {amount}")
        return self._emit(f"select i1 {empty}, {llvm_type} 0, {llvm_type} {lowered}")

    def _bfi(self, dtype: Dtype, insert: str, base: str, pos: str, length: str) -> str:
        """`base` with the `length` bits from `pos` replaced by the low bits of `insert`. A position at or above the top
        leaves `base` unchanged, and the part of the field above the top is clipped by the shifts."""
        llvm_type, bits = ScalarType.of(dtype), dtype.bits
        position, in_range = self._position(pos, bits)
        shift = self._count(self._emit(f"select i1 {in_range}, i32 {position}, i32 0"), llvm_type)
        _, empty, room = self._length(length, bits)
        ones = self._emit(f"lshr {llvm_type} {ALL_ONES}, {self._count(room, llvm_type)}")
        mask = self._emit(f"select i1 {empty}, {llvm_type} 0, {llvm_type} {ones}")
        shifted_mask = self._emit(f"shl {llvm_type} {mask}, {shift}")
        field = self._emit(f"select i1 {in_range}, {llvm_type} {shifted_mask}, {llvm_type} 0")
        moved = self._emit(f"shl {llvm_type} {insert}, {shift}")
        inverse = self._emit(f"xor {llvm_type} {field}, {ALL_ONES}")
        kept = self._emit(f"and {llvm_type} {base}, {inverse}")
        placed = self._emit(f"and {llvm_type} {moved}, {field}")
        return self._emit(f"or {llvm_type} {kept}, {placed}")

    def _byte_perm(self, x: str, y: str, selector: str) -> str:
        """Byte n of the result is byte `selector >> 4n & 7` of `y:x`, or the sign of that byte when bit 3 is set
        (PRMT)."""
        low = self._emit(f"zext i32 {x} to i64")
        upper = self._emit(f"zext i32 {y} to i64")
        high = self._emit(f"shl i64 {upper}, 32")
        source = self._emit(f"or i64 {low}, {high}")
        result = ""
        for n in range(4):
            shifted = self._emit(f"lshr i32 {selector}, {4 * n}")
            control = self._emit(f"and i32 {shifted}, 15")
            index = self._emit(f"and i32 {control}, 7")
            wide_index = self._emit(f"zext i32 {index} to i64")
            bit_offset = self._emit(f"mul i64 {wide_index}, 8")
            moved = self._emit(f"lshr i64 {source}, {bit_offset}")
            byte = self._emit(f"and i64 {moved}, 255")
            byte32 = self._emit(f"trunc i64 {byte} to i32")
            top = self._emit(f"and i32 {byte32}, 128")
            top_set = self._emit(f"icmp ne i32 {top}, 0")
            fill = self._emit(f"select i1 {top_set}, i32 255, i32 0")
            replicate_bit = self._emit(f"and i32 {control}, 8")
            replicate = self._emit(f"icmp ne i32 {replicate_bit}, 0")
            chosen = self._emit(f"select i1 {replicate}, i32 {fill}, i32 {byte32}")
            placed = self._emit(f"shl i32 {chosen}, {8 * n}")
            result = placed if not result else self._emit(f"or i32 {result}, {placed}")
        return result

    def _count(self, value: str, llvm_type: str) -> str:
        """A u32 count below the width, as the operand type `llvm_type`: zero extended, which keeps its value."""
        return value if llvm_type == "i32" else self._emit(f"zext i32 {value} to {llvm_type}")

    def _emit(self, instruction: str) -> str:
        return self.function.compute(instruction)

    def _factor(self, value: str, true: int) -> str:
        """`value` when the minterm needs it set, and its complement when it needs it clear."""
        return value if true else self._emit(f"xor i32 {value}, {ALL_ONES}")

    def _funnel(self, name: str, lo: str, hi: str, shift: str) -> str:
        """`funnelshift_l` is the upper word of `hi:lo` shifted left by `shift & 31`, and `funnelshift_r` the lower
        word shifted right. The clamped forms shift by at most 32, which is `lo` for a left shift and `hi` for a
        right one."""
        left, clamped = name.startswith("funnelshift_l"), name.endswith("c")
        amount = shift
        if clamped:
            below = self._emit(f"icmp ult i32 {shift}, 32")
            amount = self._emit(f"select i1 {below}, i32 {shift}, i32 32")
        count = self._emit(f"and i32 {amount}, 31")
        value = self.function.invoke(
            "llvm.fshl.i32" if left else "llvm.fshr.i32", "i32", (("i32", hi), ("i32", lo), ("i32", count))
        )
        if not clamped:
            return value
        whole = self._emit(f"icmp eq i32 {amount}, 32")
        return self._emit(f"select i1 {whole}, i32 {lo if left else hi}, i32 {value}")

    def _length(self, length: str, bits: int) -> tuple[str, str, str]:
        """`length & 255` capped at the width, whether that is zero, and the bits above the field: `bits - capped`, or
        zero for an empty field, so that a shift by it stays below the width."""
        low = self._emit(f"and i32 {length}, 255")
        short = self._emit(f"icmp ult i32 {low}, {bits}")
        capped = self._emit(f"select i1 {short}, i32 {low}, i32 {bits}")
        empty = self._emit(f"icmp eq i32 {capped}, 0")
        gap = self._emit(f"sub i32 {bits}, {capped}")
        return capped, empty, self._emit(f"select i1 {empty}, i32 0, i32 {gap}")

    def _lop3(self, a: str, b: str, c: str, table: int) -> str:
        """Each result bit is the table bit at index `a << 2 | b << 1 | c`, so the result is the OR of the minterms
        whose table bit is set."""
        terms = []
        for index in range(8):
            if not table >> index & 1:
                continue
            x, y, z = (self._factor(value, index & bit) for value, bit in ((a, 4), (b, 2), (c, 1)))
            both = self._emit(f"and i32 {x}, {y}")
            terms.append(self._emit(f"and i32 {both}, {z}"))
        if not terms:
            return "0"
        result = terms[0]
        for term in terms[1:]:
            result = self._emit(f"or i32 {result}, {term}")
        return result

    def _pattern(self, name: str, operand: Operand, dtype: Dtype, span: Span | None) -> str:
        """A bit operation on an integer's pattern, which LLVM computes at the operand's width.

        A count is widened or truncated to the u32 result: zero bits count as the width, and `first_set` of no bit is
        zero. `reverse_bits` keeps the operand's type."""
        width, value = operand.dtype.bits, operand.text
        integer = f"i{width}"
        match name:
            case "reverse_bits":
                return self.function.invoke(f"llvm.bitreverse.{integer}", integer, ((integer, value),))
            case "popcount":
                count = self.function.invoke(f"llvm.ctpop.{integer}", integer, ((integer, value),))
            case "leading_zeros":
                count = self.function.invoke(f"llvm.ctlz.{integer}", integer, ((integer, value), ("i1", "false")))
            case _:
                index = self.function.invoke(f"llvm.cttz.{integer}", integer, ((integer, value), ("i1", "false")))
                position = self._emit(f"add {integer} {index}, 1")
                none = self._emit(f"icmp eq {integer} {value}, 0")
                count = self._emit(f"select i1 {none}, {integer} 0, {integer} {position}")
        if width == dtype.bits:
            return count
        opcode = "zext" if width < dtype.bits else "trunc"
        return self._emit(f"{opcode} {integer} {count} to {ScalarType.of(dtype, span)}")

    def _position(self, pos: str, bits: int) -> tuple[str, str]:
        """`pos & 255`, and whether that is below the width."""
        position = self._emit(f"and i32 {pos}, 255")
        return position, self._emit(f"icmp ult i32 {position}, {bits}")

    def value(self, name: str, dtype: Dtype, operands: Sequence[Operand], span: Span | None) -> str:
        if name in BIT_OPERATIONS:
            return self._pattern(name, operands[0], dtype, span)
        row = name.removeprefix("bits.")
        x, *rest = (operand.text for operand in operands)
        match row:
            case "bfe":
                return self._bfe(dtype, x, *rest)
            case "bfi":
                return self._bfi(dtype, x, *rest)
            case "byte_perm":
                return self._byte_perm(x, *rest)
            case "funnelshift_l" | "funnelshift_lc" | "funnelshift_r" | "funnelshift_rc":
                return self._funnel(row, x, *rest)
            case "lop3":
                return self._lop3(x, rest[0], rest[1], self._table(operands[3], span))
        raise TargetError(
            f"the {name} intrinsic",
            TARGET,
            NO_LOWERING,
            "use krn.math's portable bit operation for the same work (popc, clz, ffs, brev), which every target lowers",
            span=span,
        )
