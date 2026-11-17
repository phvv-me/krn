"""A relayout of a register tile between two lane maps, through shared memory, printed as IR. When an element changes
lane, a barrier first frees the staging tile for reuse, each lane stores the elements it owns under the source map at
their swizzled addresses, a second barrier orders those stores before any load, and each lane then loads the elements
it owns under the target map. The relayout carries these barriers itself, so the user never writes one for it. The
compile-time check that the stores and loads are bank free is `Layout.verify_exchange`, run when the exchange is
built."""

from krn.compiler.lanes import Layout
from krn.compiler.layout import SharedLayout

from .address import SHARED_SPACE, SharedAddress
from .distribute import Distribution
from .function import Function
from .shared_arrays import SharedArrays


class Exchange:
    """Moves the registers of one tile from the source map to the target map through a shared tile of `layout`."""

    def __init__(
        self,
        function: Function,
        lane: str,
        symbol: str,
        layout: SharedLayout,
        source: Layout,
        target: Layout,
        arrays: SharedArrays,
    ) -> None:
        self.staged = source.moves_between_lanes(target)
        target.verify_exchange(source, layout)
        self.addresses = SharedAddress(function, symbol, layout, arrays)
        self.function = function
        self.source = Distribution(function, lane, source)
        self.target = Distribution(function, lane, target)

    @property
    def bytes(self) -> int:
        """The bytes of the shared tile: its rows at the row stride, which the caller declares as a module global."""
        return self.addresses.layout.shape.rows * self.addresses.layout.swizzle.row_stride

    def relayout(self, values: str, moved: str, element: str, align: int) -> None:
        """Stores each register of the local array `values` under the source map and loads the target map's registers
        into the local array `moved`. Both arrays hold `element` values and are declared by the caller. An exchange that
        changes lanes is bracketed by two barriers, before the stores and between them and the loads."""
        f = self.function
        if self.staged:
            f.barrier()
        for register in range(self.source.layout.registers):
            pointer = self._typed(element, self.addresses.pointer(*self.source.coordinates(register)))
            value = f.compute(f"load {element}, {f.element(values, element, str(register))}, align {align}")
            f.emit(f"store {element} {value}, {pointer}, align {align}")
        if self.staged:
            f.barrier()
        for register in range(self.target.layout.registers):
            pointer = self._typed(element, self.addresses.pointer(*self.target.coordinates(register)))
            value = f.compute(f"load {element}, {pointer}, align {align}")
            f.emit(f"store {element} {value}, {f.element(moved, element, str(register))}, align {align}")

    def _typed(self, element: str, pointer: str) -> str:
        """The shared pointer `pointer` as a pointer to `element`, the operand of its access."""
        return self.function.dialect.typed_pointer(self.function, SHARED_SPACE, element, pointer)
