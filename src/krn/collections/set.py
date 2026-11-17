"""Fixed integer sets: batched operations, unspecified order, no growth or popitem.

len and keys sync. All key bit patterns are valid, including all ones.
"""

from krn import Items, Vector
from krn.types import u32

from . import engine
from ._table import Inserted, Key, Table


class Set[K: Key](Table[K]):
    """The first batch fixes the key dtype; capacity is the expected unique count."""

    def add(self, keys: Vector[K]) -> Inserted:
        batch = self._keys(keys)
        results = self.device._empty(u32, keys.shape[0])
        engine.add(self._storage(), self._side, batch, results, launch=Items(keys.shape[0]))
        return self._counts(results)

    def keys(self) -> Vector[K]:
        """An independent snapshot in unspecified order."""
        return self.device._upload(self._snapshot()[0])
