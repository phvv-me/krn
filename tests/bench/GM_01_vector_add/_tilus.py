"""GPU MODE problem 1 in Tilus: a + b, the script of Tilus's vector-add example (examples/vector_add/vector_add.py,
revision v0.2.0) as it stands; 1024 elements a block and 4 warps."""

import pytest
import tilus
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy
from tilus import float32, int32
from tilus.utils import cdiv


class VectorAdd(tilus.Script):
    def __init__(self) -> None:
        super().__init__()
        self.block_elems = 1024

    def __call__(self, n: int32, a_ptr: ~float32, b_ptr: ~float32, c_ptr: ~float32):
        self.attrs.blocks = (cdiv(n, self.block_elems),)
        self.attrs.warps = 4

        offset: int32 = self.block_elems * self.blockIdx.x

        ga = self.global_view(a_ptr, dtype=float32, shape=[n])
        gb = self.global_view(b_ptr, dtype=float32, shape=[n])
        gc = self.global_view(c_ptr, dtype=float32, shape=[n])

        ra = self.load_global(ga, offsets=[offset], shape=[self.block_elems])
        rb = self.load_global(gb, offsets=[offset], shape=[self.block_elems])
        self.store_global(gc, ra + rb, offsets=[offset])


KERNEL = VectorAdd()


def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(a)
    KERNEL(a.numel(), a, b, out)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: tilus needs a CUDA device here")
    a, b = data.inputs
    data.check(to_numpy(bench(vector_add)(hold(a, "cuda"), hold(b, "cuda"))))
