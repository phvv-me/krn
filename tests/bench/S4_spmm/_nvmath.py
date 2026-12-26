"""Direct cuSPARSE SpMM with the same compressed buffers into one output made before the timed calls. A 2:4 matrix
goes to cuSPARSELt and a symmetric one to cuBLAS."""

import ctypes
import weakref
from contextlib import ExitStack
from functools import partial
from time import perf_counter_ns

import pytest
import torch
from cuda.bindings.runtime import cudaDataType
from kbench import setup
from kbench.marker import preparation
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from nvmath.bindings import cusparse as sp

from tests.bench.common.py.dense_operand import dense
from tests.bench.common.py.nvmath_structured import Mirrored, PairedRows
from tests.bench.common.py.packed_rows import check_output
from tests.bench.common.py.torch_rows import compressed

from . import common

TYPES = {
    torch.float16: cudaDataType.CUDA_R_16F,
    torch.bfloat16: cudaDataType.CUDA_R_16BF,
    torch.float32: cudaDataType.CUDA_R_32F,
}


def descriptor(packed, k, dtype):
    pointers, columns, values, m, count, _, side = packed
    addresses = pointers.data_ptr(), columns.data_ptr(), values.data_ptr()
    index = sp.IndexType.INDEX_32I
    base = sp.IndexBase.ZERO
    if side == 0:
        return sp.create_coo(m, k, count, *addresses, index, base, dtype)
    if side == 1:
        return sp.create_csr(m, k, count, *addresses, index, index, base, dtype)
    return sp.create_bsr(
        m // side, k // side, columns.numel(), side, side, *addresses, index, index, base, dtype, sp.Order.ROW
    )


class Product:
    """Create descriptors and scratch on first use. Each input set owns its buffers."""

    def __init__(self, packed, right, algorithm):
        self.packed = packed
        self.right = right
        self.algorithm = algorithm
        self.args = None
        self.out = None

    def initialize(self, out):
        k, n = self.right.shape
        dtype = TYPES[out.dtype]
        with ExitStack() as resources:
            handle = sp.create()
            resources.callback(sp.destroy, handle)
            sp.set_stream(handle, torch.cuda.current_stream().cuda_stream)
            a = descriptor(self.packed, k, dtype)
            resources.callback(sp.destroy_sp_mat, a)
            b = sp.create_dn_mat(k, n, n, self.right.data_ptr(), dtype, sp.Order.ROW)
            resources.callback(sp.destroy_dn_mat, b)
            self.c = sp.create_dn_mat(out.shape[0], n, n, out.data_ptr(), dtype, sp.Order.ROW)
            resources.callback(sp.destroy_dn_mat, self.c)
            self.alpha, self.beta = ctypes.c_float(1), ctypes.c_float(0)
            op = sp.Operation.NON_TRANSPOSE
            args = (
                handle,
                op,
                op,
                ctypes.addressof(self.alpha),
                a,
                b,
                ctypes.addressof(self.beta),
                self.c,
                cudaDataType.CUDA_R_32F,
                self.algorithm,
            )
            size = sp.sp_mm_buffer_size(*args)
            self.workspace = torch.empty(size, device=out.device, dtype=torch.uint8)
            self.args = (*args, self.workspace.data_ptr())
            if self.algorithm == sp.SpMMAlg.CSR_ALG3:
                sp.sp_mm_preprocess(*self.args)
            weakref.finalize(self, resources.pop_all().close)

    def multiply(self):
        if self.args is None:
            self.out = self.right.new_empty((self.packed[3], self.right.shape[1]))
            self.initialize(self.out)
        sp.sp_mm(*self.args)
        return self.out


@preparation
def compare(data, bench, *, repeatable=False):
    a, b = data.inputs
    packed = compressed(data, a)
    if max(a.shape[0], a.shape[1], packed[4]) > 2**31 - 1:
        raise NamedRefusal("unsupported: cuSPARSE needs signed 32-bit indices for these buffers")
    if repeatable:
        algorithm = sp.SpMMAlg.CSR_ALG3 if data.structure == "csr" else sp.SpMMAlg.COO_ALG2
    else:
        algorithm = sp.SpMMAlg.BSR_ALG1 if packed[-1] > 1 else sp.SpMMAlg.DEFAULT
    product = Product(packed, hold(b, "cuda"), algorithm)
    data.product_route = f"cusparse.{algorithm.name.lower()}"
    common.charge(data)
    check_output(data, to_numpy(bench(product.multiply)()))


@preparation
def paired(data, bench):
    a, b = data.inputs
    common.need_halves(a)
    left, right = dense(data, a, partial(hold, device="cuda")), hold(common.whole_columns(b), "cuda")
    start = perf_counter_ns()
    product = PairedRows(left, right)
    torch.cuda.synchronize()
    data.pack_ns += perf_counter_ns() - start
    data.storage_bytes = product.packed.nbytes
    data.metadata_bytes = data.storage_bytes - a.nbytes // 2
    data.product_route = "cusparselt.matmul"
    common.charge(data)
    check_output(data, to_numpy(bench(product.multiply)())[:, : b.shape[1]])


@preparation
def mirrored(data, bench):
    a, b = data.inputs
    product = Mirrored(dense(data, a, partial(hold, device="cuda")), hold(b, "cuda"))
    data.product_route = "cublas.ssymm"
    common.charge(data)
    check_output(data, to_numpy(bench(product.multiply)()))


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    {"nm": paired, "symmetric": mirrored}.get(data.structure, compare)(data, bench)
