"""2:4 structured sparse product in Helion: a named refusal.

The product this folder times runs on the sparse tensor cores (mma.sp, through cuSPARSELt in torch). Helion 1.6.0
lowers torch.addmm and hl.dot to Triton's dense tl.dot only and has no lowering of a 2:4 compressed operand: a
SparseSemiStructuredTensor passed to a Helion matmul is tiled as if it were dense storage. A dense product over the
pruned A would time another measurement, so none is written."""

from importlib.metadata import version

from kbench import setup
from kbench.plugin import NamedRefusal


@setup
def check(data, bench):
    raise NamedRefusal(
        f"unsupported: Helion {version('helion')} lowers no 2:4 sparse tensor-core product (torch.addmm and hl.dot "
        "become Triton's dense tl.dot, and a semi-structured compressed operand has no lowering)"
    )
