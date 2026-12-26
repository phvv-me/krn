"""cuBLAS Gram products over compressed bands with full FP32 output."""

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


class Product:
    def __init__(self, packed):
        self.packed = packed
        self.handle = cublas.create()
        weakref.finalize(self, cublas.destroy, self.handle)
        cublas.set_stream(self.handle, torch.cuda.current_stream().cuda_stream)
        self.one = ctypes.c_float(1)
        self.zero = ctypes.c_float(0)

    def gram(self):
        return self._triangle(False)

    def syrkx(self):
        return self._triangle(True)

    def _triangle(self, extended):
        x, ids, unit = bands(self.packed)
        rows = x.float().contiguous()
        count, n, k = rows.shape
        result = rows.new_empty((count, n, n))
        update = cublas.ssyrkx if extended else cublas.ssyrk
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
                *(operand if extended else ()),
                ctypes.addressof(self.zero),
                result[i].data_ptr(),
                n,
            )
        lower = merge(result.tril_(), ids, unit)
        return lower + lower.tril(-1).T

    def batched(self):
        """Read the original code width and accumulate every band in FP32."""
        x, ids, unit = bands(self.packed)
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
        return merge(result, ids, unit)
