from collections.abc import Sequence

from ....compiler.dtypes import BF16, F16, Dtype
from ....errors import Span, TargetError
from .family import Family
from .llvm_type import TARGET, ScalarType
from .math_functions import MathFunctions
from .operand import Operand

PAIR_LANES = {"half2": (F16, "f16"), "bfloat162": (BF16, "bf16")}
PAIR_BINARY = {"add": "fadd", "sub": "fsub", "mul": "fmul"}
PAIR_INTRINSIC = {"fma": "fma"}
SIGN_BITS = 0x80008000
MAGNITUDE_BITS = 0x7FFF7FFF
OPEN = "the pair operation {name} has no NVVM lowering yet (#nvvm-math)"


class FloatPair(Family):
    """Prints the float pair rows of the `half2.` and `bfloat162.` catalog rows, a u32 word holding two lanes of one
    float type."""

    names = frozenset(PAIR_LANES)

    def _arithmetic(self, name: str, dtype: Dtype, suffix: str, words: Sequence[str]) -> str:
        """The word of a lane-wise arithmetic row, computed on the vectors of its operands."""
        vector = f"<2 x {ScalarType.of(dtype)}>"
        pairs = [self.function.compute(f"bitcast i32 {word} to {vector}") for word in words]
        if name in PAIR_BINARY:
            result = self.function.compute(f"{PAIR_BINARY[name]} {vector} {pairs[0]}, {pairs[1]}")
        elif name in ("min", "max"):
            result = self._extremum(name, dtype, vector, pairs)
        elif name in PAIR_INTRINSIC:
            arguments = tuple((vector, pair) for pair in pairs)
            result = self.function.invoke(f"llvm.{PAIR_INTRINSIC[name]}.v2{suffix}", vector, arguments)
        else:
            raise TargetError(
                f"the pair row {name}",
                TARGET,
                OPEN.format(name=name),
                "use the two-lane pair form of the operation, which this target lowers",
            )
        return self.function.compute(f"bitcast {vector} {result} to i32")

    def _extremum(self, name: str, dtype: Dtype, vector: str, pairs: Sequence[str]) -> str:
        """The larger or smaller of two pairs, each lane picked with the scalar extremum's predicate, so a NaN in either
        operand of a lane is that lane's result, as `np.maximum` gives it."""
        relation = "gt" if name == "max" else "lt"
        result = "zeroinitializer"
        for index in range(2):
            a, b = (self.function.compute(f"extractelement {vector} {pair}, i32 {index}") for pair in pairs)
            picked = MathFunctions(self.function).pick(relation, dtype, a, b)
            result = self.function.compute(
                f"insertelement {vector} {result}, {ScalarType.of(dtype)} {picked}, i32 {index}"
            )
        return result

    def _lane(self, lane: str, word: str, index: int) -> str:
        """The float32 value of one lane of `word`, widened exactly."""
        vector = f"<2 x {lane}>"
        pair = self.function.compute(f"bitcast i32 {word} to {vector}")
        element = self.function.compute(f"extractelement {vector} {pair}, i32 {index}")
        return self.function.compute(f"fpext {lane} {element} to float")

    def _pack(self, lane: str, lo: str, hi: str) -> str:
        """The word whose low lane is `lo` and high lane is `hi`, each rounded once to the lane type."""
        vector = f"<2 x {lane}>"
        pair = "zeroinitializer"
        for index, value in enumerate((lo, hi)):
            narrow = self.function.dialect.halved(self.function, value, lane)
            pair = self.function.compute(f"insertelement {vector} {pair}, {lane} {narrow}, i32 {index}")
        return self.function.compute(f"bitcast {vector} {pair} to i32")

    def value(self, name: str, dtype: Dtype, operands: Sequence[Operand], span: Span | None) -> str:
        """The word or float that `name` computes from `operands`, which are words, or floats for `pack`."""
        module, _, row = name.partition(".")
        part, suffix = PAIR_LANES[module]
        lane, words = ScalarType.of(part), [operand.text for operand in operands]
        match row:
            case "neg":
                return self.function.compute(f"xor i32 {words[0]}, {SIGN_BITS}")
            case "abs":
                return self.function.compute(f"and i32 {words[0]}, {MAGNITUDE_BITS}")
            case "pack":
                return self._pack(lane, *words)
            case "low" | "high":
                return self._lane(lane, words[0], 0 if row == "low" else 1)
        return self._arithmetic(row, part, suffix, words)
