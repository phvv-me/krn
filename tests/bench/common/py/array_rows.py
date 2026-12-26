"""Build the same physical row buffers for native library controls."""

import numpy as np
from kbench.marker import preparation

from krn.la.sparse.build import bsr_arrays, coo_arrays, csr_arrays, ell_arrays
from tests.bench.common.py.packed_rows import packed_type


@preparation
def arrays(mode, matrix):
    dtype = packed_type(matrix)
    if mode == "ell":
        a = ell_arrays(matrix, dtype)
        pointers, columns, size, side = None, a.indices, a.width, -1
    elif mode == "coo":
        a = coo_arrays(matrix, dtype)
        pointers, columns, side = a.row_indices, a.column_indices, 0
        size = int(a.lengths.max(initial=0))
    else:
        side = 1 if mode == "csr" else int(mode[3:])
        a = csr_arrays(matrix, dtype) if side == 1 else bsr_arrays(matrix, side, dtype)
        pointers, columns = a.indptr, a.indices
        size = int(np.diff(pointers).max(initial=0)) * side
    if a.values.dtype != matrix.dtype:
        raise ValueError("Packed values changed precision")
    return (pointers, columns, a.values), a.rows, a.values.size, size, side
