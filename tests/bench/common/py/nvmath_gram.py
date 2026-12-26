"""cuBLAS Gram products with FP32 output: of compressed bands, and of a dense matrix into one half."""

import ctypes
import weakref

import torch
from cuda.bindings.runtime import cudaDataType
from nvmath.bindings import cublas

from tests.bench.common.py.gram_rows import bands, merge

_INPUT = {
    torch.float32: cudaDataType.CUDA_R_32F,
    torch.float16: cudaDataType.CUDA_R_16F,
    torch.bfloat16: cudaDataType.CUDA_R_16BF,
}


class Calls:
    """The cuBLAS calls on a stack of matrices, each its own X."""

    def __init__(self, operand):
        self.operand = operand
        self.handle = cublas.create()
        weakref.finalize(self, cublas.destroy, self.handle)
        cublas.set_stream(self.handle, torch.cuda.current_stream().cuda_stream)
        self.one = ctypes.c_float(1)
        self.zero = ctypes.c_float(0)

    def halves(self, x, update):
        """The lower half of each X Xᵀ, from X converted to FP32."""
        rows = x.float().contiguous()
        count, n, k = rows.shape
        result = rows.new_empty((count, n, n))
        for i in range(count):
            operand = (rows[i].data_ptr(), k)
            update(
                self.handle,
                cublas.FillMode.UPPER,
                cublas.Operation.T,
                n,
                k,
                ctypes.addressof(self.one),
                *operand,
                *(operand if update is cublas.ssyrkx else ()),
                ctypes.addressof(self.zero),
                result[i].data_ptr(),
                n,
            )
        return result

    def products(self, x):
        """Each whole X Xᵀ, from X in its own width and accumulated in FP32."""
        count, n, k = x.shape
        result = x.new_empty((count, n, n), dtype=torch.float32)
        if x.stride(2) == 1:
            left, right, ld = cublas.Operation.T, cublas.Operation.N, x.stride(1)
        elif x.stride(1) == 1:
            left, right, ld = cublas.Operation.N, cublas.Operation.T, x.stride(2)
        else:
            raise ValueError("expected a contiguous row or column")
        operand = x.data_ptr(), _INPUT[x.dtype], ld, x.stride(0)
        cublas.gemm_strided_batched_ex(
            self.handle,
            left,
            right,
            n,
            n,
            k,
            ctypes.addressof(self.one),
            *operand,
            *operand,
            ctypes.addressof(self.zero),
            result.data_ptr(),
            cudaDataType.CUDA_R_32F,
            n,
            n * n,
            count,
            cublas.ComputeType.COMPUTE_32F,
            cublas.GemmAlgo.DFALT,
        )
        return result


class Banded(Calls):
    """X Xᵀ of compressed rows, a product a band, whose intervals are matched afterwards."""

    def gram(self):
        return self._reflected(cublas.ssyrk)

    def syrkx(self):
        return self._reflected(cublas.ssyrkx)

    def batched(self):
        x, ids, unit = bands(self.operand)
        return merge(self.products(x), ids, unit)

    def _reflected(self, update):
        x, ids, unit = bands(self.operand)
        lower = merge(self.halves(x, update).tril_(), ids, unit)
        return lower + lower.tril(-1).T


class Dense(Calls):
    """X Xᵀ of a dense X, one half of it but where GEMM writes both."""

    def gram(self):
        return self.halves(self.operand[None], cublas.ssyrk)[0]

    def syrkx(self):
        return self.halves(self.operand[None], cublas.ssyrkx)[0]

    def batched(self):
        return self.products(self.operand[None])[0]
