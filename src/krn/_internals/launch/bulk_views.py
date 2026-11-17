"""The launch check of the bulk copies a kernel makes. A bulk copy moves one run of bytes from an aligned base, so each
launch tensor a bulk copy reads or writes must be a dense view whose base is 16-byte aligned. The IR does not carry the
strides of a launch view, so the names are read once per plan and the views are checked at each launch."""

from collections.abc import Mapping

from krn._internals.layout.view import LayoutError, ViewDescriptor
from krn.compiler.capture import BULK_ALIGNMENT, BULK_COPIES
from krn.compiler.ir import Intrinsic, Kernel, Load
from krn.compiler.numerics import expressions
from krn.errors import UnalignedArrayError
from krn.frontend.memory import Space
from krn.runtime.api import HostArgument
from krn.runtime.cuda_launch import LaunchTensor


def bulk_tensors(kernel: Kernel) -> tuple[str, ...]:
    """The launch tensors that a bulk copy of `kernel` reads or writes, in parameter order. A block-shared array is not
    one: its storage is the block's own, which the copy addresses directly."""
    named = {
        operand.tensor.path[0]
        for found in expressions(kernel)
        if isinstance(found, Intrinsic) and found.name in BULK_COPIES
        for operand in found.args[:2]
        if isinstance(operand, Load) and operand.tensor.space is Space.GLOBAL
    }
    return tuple(name for name, _ in kernel.abi if name in named)


def check_bulk_views(tensors: tuple[str, ...], arguments: Mapping[str, HostArgument | LaunchTensor]) -> None:
    """Refuse the first bulk-copied launch tensor whose view is not dense or whose base is not 16-byte aligned, naming
    its stride or offset and the fix. An argument that is not a launch tensor is not checked here."""
    for name in tensors:
        match arguments.get(name):
            case LaunchTensor(view=view, pointer=pointer):
                _check_view(name, view, pointer)


def _check_view(name: str, view: ViewDescriptor, pointer: int) -> None:
    fix = "pass a contiguous copy of it, which is dense and starts aligned"
    if not _dense(view):
        raise LayoutError(
            f"the bulk copy of `{name}` needs a dense view, but its byte strides are {view.byte_strides} over shape "
            f"{view.shape}: {fix}"
        )
    base = pointer + view.byte_offset
    if base % BULK_ALIGNMENT:
        raise UnalignedArrayError(
            f"the bulk copy of `{name}` needs a {BULK_ALIGNMENT}-byte aligned base, but its byte offset "
            f"{view.byte_offset} leaves address {base} unaligned: krn never copies silently, so copy it yourself with "
            "`.copy()`, which allocates dense storage aligned for its dtype"
        )


def _dense(view: ViewDescriptor) -> bool:
    """Whether the elements of `view` fill their bytes in row-major order, so a copy of its extent is one run of
    bytes."""
    if 0 in view.shape:
        return True
    expected = view.itemsize
    for extent, stride in reversed(tuple(zip(view.shape, view.byte_strides, strict=True))):
        if extent == 1:
            continue
        if stride != expected:
            return False
        expected *= extent
    return True
