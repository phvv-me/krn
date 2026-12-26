"""Place an operand as it lies, for a call that reads its structure from the full array or not at all."""

from time import perf_counter_ns

from kbench.marker import preparation


@preparation
def dense(data, matrix, upload):
    start = perf_counter_ns()
    placed = upload(matrix)
    data.pack_ns = perf_counter_ns() - start
    data.storage_bytes, data.metadata_bytes = matrix.nbytes, 0
    return placed
