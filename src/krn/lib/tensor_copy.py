from .. import Matrix, Tensor, Vector, block, items, kernel
from .. import types as T
from ..compiler.dtypes import from_sketch

COPY_TILE = {False: (64, 64), True: (32, 64)}


@kernel
def copy_vector[E: T.Scalar](x: Vector[E], out: Vector[E]) -> None:
    for i in items(out.shape[0]):
        out[i] = x[i]


@kernel
def copy_matrix[E: T.Scalar](x: Matrix[E], out: Matrix[E], height: int, width: int) -> None:
    rows, cols = block.tile(height, width)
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
    rank-one to rank-three source. A matrix is copied in tiles of 4 to 16 KiB (`COPY_TILE`, by whether its element is
    wider than 2 bytes): whole lines of memory a row, and for a transposed source a stage in shared memory."""
    out = source.device._empty(source.dtype, *source.shape)
    copy_into(source, out)
    return out


def copy_into[E: T.Scalar](source: Tensor[E], out: Tensor[E]) -> None:
    """`source` into `out`, a tensor of its shape and element type, for a rank-one to rank-three source."""
    match source.shape:
        case (_,):
            copy_vector(source, out)
        case (_, _):
            copy_matrix(source, out, *COPY_TILE[from_sketch(source.dtype).storage_bytes > 2])
        case (_, _, _):
            copy_cube(source, out)
        case _:
            raise TypeError(
                f"a contiguous copy takes a tensor of rank 1 to 3, and this tensor has rank {len(source.shape)}"
            )
