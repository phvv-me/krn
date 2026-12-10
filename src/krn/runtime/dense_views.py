from .._internals.layout import ViewDescriptor
from ..compiler.dtypes import from_sketch
from ..types.numbers.scalar import Scalar
from .arguments import CARD_NUMPY, dtype_name, numpy_dtype, refuse_sub_byte
from .constants import LAYOUTS_KEPT


class DenseViews:
    """The contiguous view of each shape and element type a device allocates, and its bytes, built and checked once a
    pair, since every allocation asks. An entry is found by its type's id, which names the type while the entry lives:
    the views keep each type they hold."""

    def __call__(self, resolved: type[Scalar], shape: tuple[int, ...]) -> tuple[ViewDescriptor, int]:
        key = (id(resolved), shape)
        try:
            return self._found[key]
        except KeyError:
            refuse_sub_byte(from_sketch(resolved), self._arch, "allocate")
            element = numpy_dtype(resolved, CARD_NUMPY)
            view = ViewDescriptor.contiguous(
                shape,
                itemsize=element.itemsize,
                dtype=dtype_name(element),
                owner=f"{self._memory} memory",
                device=self._memory,
            )
            if len(self._found) >= LAYOUTS_KEPT:
                self._found.clear()
                self._types.clear()
            self._types.add(resolved)
            found = self._found[key] = (view, max(view.span_bytes, 1))
            return found

    def __init__(self, arch: str, memory: str) -> None:
        """arch: the target that refuses a type held below a byte. memory: the device's name in a view, such as cuda."""
        self._arch, self._memory = arch, memory
        self._found: dict[tuple[int, tuple[int, ...]], tuple[ViewDescriptor, int]] = {}
        self._types: set[type[Scalar]] = set()
