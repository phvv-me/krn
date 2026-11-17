"""The block-shared arrays of a printed module. The arrays that fit the 48 KiB of static shared memory are module
globals, and the rest share one extern dynamic array, each at its offset, which the launch sizes with
`Module.dynamic_shared`. On AIR a global is an array pointer, so each array's operand is its `i8` view, which an access
offsets by bytes and bitcasts to its element."""

from krn.compiler.admission import STATIC_SHARED_BYTES
from krn.compiler.capture import BULK_ALIGNMENT

from .dialect import THREADGROUP_SPACE, Dialect

DYNAMIC = "@krn.dynamic_shared"


def _aligned(offset: int, align: int) -> int:
    return -(-offset // align) * align


class SharedArrays:
    """The block-shared arrays a module declares, by symbol. `operand` is the pointer an access prints: the global, or
    a constant expression at the array's offset in the dynamic array."""

    def __init__(self, dialect: Dialect) -> None:
        self._dialect = dialect
        self._globals: list[str] = []
        self._arguments: list[tuple[str, int, int]] = []  # host only: each argument's operand, bytes and alignment
        self._operands: dict[str, str] = {}
        self._static = 0
        self._dynamic = 0

    @property
    def total(self) -> int:
        """The bytes of every array, static and dynamic."""
        return self._static + self._dynamic

    @property
    def dynamic_bytes(self) -> int:
        """The bytes of the dynamic array, which a launch requests beyond the static arrays."""
        return self._dynamic

    def declare(self, symbol: str, element: str, count: int, align: int, width: int) -> None:
        """Places `count` elements of `width` bytes, typed `element`, under `symbol`. The array is static while the
        static arrays still fit, and otherwise at the next `align` boundary of the dynamic array. Every array starts on
        a bulk copy's boundary, since a bulk copy addresses an array at its base and ptxas may place a smaller array
        before it; the declared alignment is what ptxas honours."""
        align = max(align, BULK_ALIGNMENT)
        size = count * width
        if (start := _aligned(self._static, align)) + size <= STATIC_SHARED_BYTES:
            self._static = start + size
            if self._dialect.shared_arguments:
                operand = f"%{symbol.removeprefix('@')}"
                self._arguments.append((operand, size, align))
                self._operands[symbol] = operand
            else:
                declaration = f"{symbol} = internal addrspace(3) global [{count} x {element}] undef, align {align}"
                self._globals.append(declaration)
                self._operands[symbol] = self._global_operand(symbol, count, element)
        else:
            offset = _aligned(self._dynamic, align)
            self._dynamic = offset + size
            self._operands[symbol] = self._dynamic_operand(offset)

    def operand(self, symbol: str) -> str:
        """The pointer an access to `symbol` prints. A symbol that was never declared is its global."""
        return self._operands.get(symbol, symbol)

    def parameters(self) -> tuple[str, ...]:
        """The pointer parameters a thread takes for the arrays it shares with its block, in declaration order. A target
        whose arrays are globals takes none."""
        return tuple(f"ptr addrspace(3) {operand}" for operand, _, _ in self._arguments)

    def chunk(self) -> tuple[tuple[int, int], ...]:
        """The (bytes, alignment) of each array a grid loop allocates for one chunk of blocks, in the order of
        `parameters`."""
        return tuple((size, align) for _, size, align in self._arguments)

    def lines(self) -> list[str]:
        """The declarations of the arrays: the globals, then the extern dynamic array when there is one."""
        if not self._dynamic:
            return list(self._globals)
        return [*self._globals, f"{DYNAMIC} = external addrspace(3) global [0 x i8], align 16"]

    def _global_operand(self, symbol: str, count: int, element: str) -> str:
        if not self._dialect.typed:
            return symbol
        array = f"[{count} x {element}] addrspace({THREADGROUP_SPACE})*"
        return f"bitcast ({array} {symbol} to i8 addrspace({THREADGROUP_SPACE})*)"

    def _dynamic_operand(self, offset: int) -> str:
        if not self._dialect.typed:
            return f"getelementptr (i8, ptr addrspace(3) {DYNAMIC}, i64 {offset})"
        base = f"bitcast ([0 x i8] addrspace({THREADGROUP_SPACE})* {DYNAMIC} to i8 addrspace({THREADGROUP_SPACE})*)"
        return f"getelementptr (i8, i8 addrspace({THREADGROUP_SPACE})* {base}, i64 {offset})"
