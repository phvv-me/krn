"""The copy behind `Tensor.copy()`: each element is read through the source's strides and stored at its own index in new
contiguous storage, so a view of any strides becomes a dense array that its copy owns.

A tile of the matrix copies its elements and the ragged edge is invalid lanes, which a store leaves alone, so one kernel
serves every shape. `Tensor.copy()` takes a vector or a matrix, as its contract says; `contiguous` also copies a
rank-three view, one element per item, for the flattens of `ein`.
"""

from krn import Matrix, Tensor, Vector, block, items, kernel
from krn import types as T


@kernel
def copy_vector[E: T.Scalar](x: Vector[E], out: Vector[E]) -> None:
    for i in items(out.shape[0]):
        out[i] = x[i]


@kernel
def copy_matrix[E: T.Scalar](x: Matrix[E], out: Matrix[E]) -> None:
    rows, cols = block.tile(16, 16)
    out[rows, cols] = x[rows, cols]


@kernel
def copy_cube[E: T.Scalar](x: Tensor[E, T.L[3]], out: Tensor[E, T.L[3]]) -> None:
    for i, j, k in items(out.shape[0], out.shape[1], out.shape[2]):
        out[i, j, k] = x[i, j, k]


def dense_copy[E: T.Scalar](source: Tensor[E]) -> Tensor[E]:
    """The copy behind `Tensor.copy()`: a vector or a matrix, in contiguous storage the device allocates for it."""
    if len(source.shape) not in (1, 2):
        raise TypeError(f"copy takes a vector or a matrix, and this tensor has rank {len(source.shape)}")
    return contiguous(source)


def contiguous[E: T.Scalar](source: Tensor[E]) -> Tensor[E]:
    """A device tensor of the same shape and element type, in contiguous storage the device allocates for it, for a
    rank-one to rank-three source."""
    match source.shape:
        case (_,):
            launch = copy_vector
        case (_, _):
            launch = copy_matrix
        case (_, _, _):
            launch = copy_cube
        case _:
            raise TypeError(
                f"a contiguous copy takes a tensor of rank 1 to 3, and this tensor has rank {len(source.shape)}"
            )
    out = source.device._empty(source.dtype, *source.shape)
    launch(source, out)
    return out
