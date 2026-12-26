"""The facts of one attention call that choose its schedule."""

from ... import Tensor
from ..._internals.dataclass import node
from ...facts.targets import CPU, Apple, Feature, Target
from ...la.sparse import Bsr, Csr, Ell, OrderedCoo, PackedRows
from ...la.sparse.rows import common_rows
from ...types import bf16, f16
from ..row_schedule import RowWork, spare_warps
from .striped import Stripes


@node
class Request:
    """Operands, packing hints and pinned settings of one call, read without touching a device buffer."""

    q: Tensor
    k: Tensor
    v: Tensor
    rows: PackedRows | None
    work: RowWork
    masked: bool = False
    modified: bool = False
    lanes: int | None = None
    key_tile: int | None = None
    way: Stripes | None = None

    @property
    def arch(self) -> str:
        """The architecture whose measured rules the call follows."""
        return self.target.rules("attention")

    @property
    def common(self) -> int:
        """Adjacent rows the packing found to hold the same keys."""
        return common_rows(self.rows)

    @property
    def cooperative(self) -> bool:
        """Whether the lanes of a warp can work on one row."""
        return not isinstance(self.target, CPU) and self.target.has(Feature.WARP_SHUFFLE)

    @property
    def half(self) -> bool:
        return self.q.dtype in (f16, bf16)

    @property
    def lane_features(self) -> int:
        """The most features one lane holds of a key it scores alone."""
        return self.warp if isinstance(self.target, Apple) else 3 * self.warp // 4

    @property
    def launched(self) -> int:
        """Rows of every batch and head."""
        batches, heads, rows, _ = self.q.shape
        return batches * heads * rows

    @property
    def narrowest(self) -> int:
        return min(self.width, self.values)

    @property
    def padding(self) -> int:
        """Percent of the four-key strips that hold no key."""
        return int(self.rows.empty_strips_percent) if isinstance(self.rows, Bsr | Ell) else 0

    @property
    def pinned(self) -> bool:
        """Whether the caller chose the schedule."""
        return self.lanes is not None or self.key_tile is not None

    @property
    def refusal(self) -> str:
        """Why the keys of a row cannot be read a tile at a time, empty where they can."""
        if not isinstance(self.rows, Csr | OrderedCoo | Bsr | Ell):
            return "needs CSR, row-ordered COO, ELL or BSR"
        if isinstance(self.rows, Bsr) and self.rows.values.shape[0] > 2**32 - 1:
            return "blocked row exceeds the 32-bit cursor limit"
        return ""

    @property
    def room(self) -> float:
        """Warps the device keeps busy for each row, 0 where it does not report its compute units."""
        return spare_warps(self.units, self.launched)

    @property
    def shortest(self) -> int:
        """Slots from which a row takes a warp: a thread does where many short rows wait for one."""
        return 8 if 0 < 8 * self.room < 1 else 1

    @property
    def side(self) -> int:
        """Rows of a stored block, 0 where every row lists its own keys."""
        return int(self.rows.block) if isinstance(self.rows, Bsr) else 0

    @property
    def target(self) -> Target:
        return self.q.device.target

    @property
    def units(self) -> int:
        return self.q.device.adapter.limits.compute_units or 0

    @property
    def values(self) -> int:
        """Features of a value."""
        return self.v.shape[3]

    @property
    def warp(self) -> int:
        return self.target.warp_size

    @property
    def widest(self) -> int:
        return max(self.width, self.values)

    @property
    def width(self) -> int:
        """Features of a query and a key."""
        return self.q.shape[3]

    def spans(self, least: int, most: int) -> bool:
        """Whether queries, keys and values all hold from `least` to `most` features."""
        return least <= self.narrowest and self.widest <= most
