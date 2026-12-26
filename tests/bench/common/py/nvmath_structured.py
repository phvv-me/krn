"""cuSPARSELt and cuBLAS products with the structure each of them reads, into one output made before the timed calls."""

import ctypes
import weakref
from contextlib import ExitStack

import torch
from cuda.bindings.runtime import cudaDataType
from kbench.plugin import NamedRefusal
from nvmath.bindings import cublas, cusparse
from nvmath.bindings import cusparseLt as lt

HALVES = {torch.float16: cudaDataType.CUDA_R_16F, torch.bfloat16: cudaDataType.CUDA_R_16BF}
ALIGNMENT = 16


class PairedRows:
    """A 2:4 matrix that cuSPARSELt compressed, times a dense one, with the kernel its own search found fastest. That
    kernel may split K, which takes a larger workspace than the search did."""

    def __init__(self, left, right):
        self.right = right
        self.out = right.new_empty((left.shape[0], right.shape[1]))
        self.alpha, self.beta = ctypes.c_float(1), ctypes.c_float(0)
        self.streams = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        with ExitStack() as resources:
            self.handle = lt.init()
            resources.callback(lt.destroy, self.handle)
            a, b, c = (self._matrix(resources, x, paired=x is left) for x in (left, right, self.out))
            plain, wide = cusparse.Operation.NON_TRANSPOSE, lt.ComputeType.COMPUTE_32F
            product = lt.matmul_descriptor_init(self.handle, plain, plain, a, b, c, c, wide)
            resources.callback(lt.matmul_descriptor_destroy, product)
            kernel = lt.matmul_alg_selection_init(self.handle, product, lt.MatmulAlg.DEFAULT)
            resources.callback(lt.matmul_alg_selection_destroy, kernel)
            self.plan = lt.matmul_plan_init(self.handle, product, kernel)
            resources.callback(lt.matmul_plan_destroy, self.plan)
            stored, scratch = lt.sp_mma_compressed_size(self.handle, self.plan)
            self.packed = self._bytes(stored)
            self.workspace = self._bytes(max(scratch, lt.matmul_get_workspace(self.handle, self.plan)))
            packing = left.data_ptr(), self.packed.data_ptr(), self.workspace.data_ptr(), self.streams.value or 0
            lt.sp_mma_compress(self.handle, self.plan, *packing)
            lt.matmul_search(*self._arguments())
            self.workspace = self._bytes(lt.matmul_get_workspace(self.handle, self.plan))
            weakref.finalize(self, resources.pop_all().close)

    def multiply(self):
        lt.matmul(*self._arguments())
        return self.out

    def _arguments(self):
        alpha, beta, streams = map(ctypes.addressof, (self.alpha, self.beta, self.streams))
        out = self.out.data_ptr()
        operands = self.packed.data_ptr(), self.right.data_ptr(), beta, out, out
        return self.handle, self.plan, alpha, *operands, self.workspace.data_ptr(), streams, 1

    def _bytes(self, size):
        return torch.empty(size, device=self.right.device, dtype=torch.uint8)

    def _matrix(self, resources, x, *, paired):
        facts = self.handle, *x.shape, x.shape[1], ALIGNMENT, HALVES[x.dtype], cusparse.Order.ROW
        half = lt.Sparsity.SPARSITY_50_PERCENT
        made = lt.structured_descriptor_init(*facts, half) if paired else lt.dense_descriptor_init(*facts)
        resources.callback(lt.mat_descriptor_destroy, made)
        return made


class Mirrored:
    """A symmetric matrix times a dense one with cuBLAS's SSYMM, which reads the lower triangle alone."""

    def __init__(self, left, right):
        if left.dtype != torch.float32:
            raise NamedRefusal("unsupported: cuBLAS SYMM multiplies FP32 and FP64 operands")
        self.left, self.right, self.out = left, right, torch.empty_like(right)
        self.alpha, self.beta = ctypes.c_float(1), ctypes.c_float(0)
        self.handle = cublas.create()
        weakref.finalize(self, cublas.destroy, self.handle)
        cublas.set_stream(self.handle, torch.cuda.current_stream().cuda_stream)

    def multiply(self):
        """The transposes, since cuBLAS stores columns: the symmetric matrix is then on the right."""
        rows, columns = self.right.shape
        cublas.ssymm(
            self.handle,
            cublas.SideMode.RIGHT,
            cublas.FillMode.UPPER,
            columns,
            rows,
            ctypes.addressof(self.alpha),
            self.left.data_ptr(),
            rows,
            self.right.data_ptr(),
            columns,
            ctypes.addressof(self.beta),
            self.out.data_ptr(),
            columns,
        )
        return self.out
