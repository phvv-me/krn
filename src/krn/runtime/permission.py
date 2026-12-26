import numpy as np

from .._internals.dataclass import value
from ..errors import TargetError
from ..types.numbers.scalar import Scalar
from .arguments import CARD_NUMPY, numpy_dtype


@value
class Permission:
    """The record of one tensor's memory. `write` lets a kernel store to it; `copy` is the grant a read-only snapshot
    was allowed under; `borrowed` is True while the bytes are the producer's and the producer is kept alive."""

    write: bool = True
    copy: bool = False
    borrowed: bool = False


OWNED = Permission()


def require_element(held: np.dtype, dtype: type[Scalar], arch: str) -> None:
    """Refuse to import an array of `held` elements as `dtype`, which would misread its bytes."""
    if held != numpy_dtype(dtype, CARD_NUMPY):
        raise TargetError(
            "from_dlpack",
            arch,
            f"the array holds {held}, not the dtype the import names",
            "name the dtype the array holds, or copy it with krn.tensor(x) to convert it",
        )


def share_reason(array: np.ndarray, write: bool, page: int | None) -> str | None:
    """Why a device cannot share the host array's memory as a tensor, or None when it can: the layout, the writable
    memory a write needs, and, where the device shares whole pages (`page` bytes), the alignment and size those need."""
    if not array.flags.c_contiguous:
        return "the array is strided, and a device tensor is dense"
    if write and not array.flags.writeable:
        return "the array is read-only, and a kernel may write its input"
    if not array.nbytes:
        return "the array is empty"
    if page is not None and (array.ctypes.data % page or array.nbytes % page):
        return (
            f"the {array.nbytes}-byte array at {array.ctypes.data:#x} is not whole pages of {page} bytes, which the "
            "device needs to share host memory"
        )
    return None


def instead_of_sharing(write: bool) -> str:
    """What the caller does when the device cannot share an import: a write needs a shareable array, and a read needs a
    snapshot or a copy."""
    if write:
        return (
            "share an array that is contiguous, writable and in whole pages, or copy it with krn.tensor(x) and write "
            "the copy"
        )
    return "pass copy=True for a read-only snapshot of the bytes, or copy the array with krn.tensor(x)"


def check_write(name: str, permission: Permission, arch: str) -> None:
    """Refuse a kernel store into a tensor whose record does not permit writes, before the launch runs: the store would
    change the producer's bytes, or land in a snapshot that no longer follows the producer."""
    if permission.write:
        return
    raise TargetError(
        f"a kernel store to `{name}`, an import that does not permit writes",
        arch,
        "the bytes belong to the producer, and a store would change them or the snapshot taken of them",
        "import it with from_dlpack(x, dtype, write=True) when the producer allows writes, or copy it with "
        "krn.tensor(x)",
    )
