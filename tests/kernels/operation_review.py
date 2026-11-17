"""Operations of the B1 review: a factory whose closures differ in their rows. The callers that reach them are in
`operation_review_callers`."""

from krn import types as T
from krn._internals.operation import operation, refuse
from krn.facts.targets import NV


def make(tag: str):
    @operation
    def made(x: T.f32) -> T.f32:
        return x * 4.0

    if tag == "no":
        refuse(made, NV, reason="this closure is refused on NVIDIA", instead="use the other closure")
    return made


ok_op = make("ok")
no_op = make("no")
