"""2:4 structured sparse product in Triton: a named refusal.

The product this folder times runs on the sparse tensor cores (mma.sp, through cuSPARSELt in torch), which read the
two kept values of every four and their metadata. Triton 3.9.0 (the bench environment) exposes no sparse dot:
triton.language has tl.dot and tl.dot_scaled only, both on dense tiles, and its source mentions no semi-structured or
2:4 operand. A dense tl.dot over the pruned A would time the dense product, another measurement, so none is written."""

import triton
from kbench import setup
from kbench.plugin import NamedRefusal


@setup
def check(data, bench):
    raise NamedRefusal(
        f"unsupported: Triton {triton.__version__} exposes no 2:4 sparse tensor-core dot (triton.language has only the "
        "dense tl.dot and tl.dot_scaled, no mma.sp), so the compressed product cannot be written"
    )
