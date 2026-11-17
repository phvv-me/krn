"""Prints one tile-only checked kernel as the `cuda.tile` module whose `ct.kernel` function cuTile compiles.

Its parameters are the launch tensors and scalars in declaration order. A struct of `Const` fields has no launch field
and is folded at capture, so it is not a parameter. A kernel with block-shared memory, per-lane errors, a grid barrier,
a captured tensor, a returned array or a struct with fields is refused before any text is printed.
"""

from krn.compiler.ir import Kernel, ParamType, StructType

from .expressions import CuTileExpressions
from .refusal import Refusal
from .statements import CuTileStatements

HEADER = "import cuda.tile as ct\n\n\n@ct.kernel\n"


class CuTileKernel:
    """Prints a kernel's function: its parameters, then its body at one indent."""

    @classmethod
    def text(cls, kernel: Kernel) -> str:
        cls._refuse_open_parts(kernel)
        params = ", ".join(name for name, kind in kernel.params if takes_argument(kind))
        body = CuTileStatements(CuTileExpressions()).block(kernel.body, depth=1)
        return f"{HEADER}def {kernel.name}({params}):\n" + "\n".join(body) + "\n"

    @staticmethod
    def _refuse_open_parts(kernel: Kernel) -> None:
        if not kernel.tiled:
            raise Refusal.thread_feature("a kernel with no tile operation, which runs one thread per item", kernel.span)
        if kernel.shared:
            raise Refusal.thread_feature("block-shared memory", kernel.span)
        if kernel.errors is not None:
            raise Refusal.thread_feature("the per-lane error records of a kernel that can fail", kernel.span)
        if kernel.cooperative:
            raise Refusal.thread_feature("the grid barrier of a cooperative kernel", kernel.span)
        if kernel.captures:
            raise Refusal.unsupported("the tensors that callables capture", kernel.span)
        if kernel.outputs:
            raise Refusal.unsupported("the arrays a kernel returns", kernel.span)
        if any(isinstance(kind, StructType) and kind.fields for _, kind in kernel.params):
            raise Refusal.unsupported("a struct parameter with runtime fields", kernel.span)


def takes_argument(kind: ParamType) -> bool:
    """Whether the printed function takes a launch argument for the parameter: a struct of `Const` fields is folded at
    capture, so it has none."""
    return not (isinstance(kind, StructType) and not kind.fields)
