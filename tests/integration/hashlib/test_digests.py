import hashlib
import itertools

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T
from krn.hashlib import md5, sha

# every padding case of a 64-byte and a 128-byte block: empty, short, the last length that fits, one past, whole blocks
LENGTHS = (0, 1, 3, 55, 56, 57, 63, 64, 65, 111, 112, 113, 119, 120, 127, 128, 129, 200, 1000)


@kernel
def md5_rows(data: Vector[T.u8], offsets: Vector[T.i64], out: Matrix[T.u32]) -> None:
    for r in items(out.shape[0]):
        for k, word in enumerate(md5(data, offsets[r], offsets[r + 1])):
            out[r, k] = word


@kernel
def sha_rows(data: Vector[T.u8], offsets: Vector[T.i64], out, bits=256) -> None:
    for r in items(out.shape[0]):
        for k, word in enumerate(sha(data, offsets[r], offsets[r + 1], bits)):
            out[r, k] = word


# each case: its kernel, its digest's words and their type
CASES = {
    "md5": (md5_rows, 4, "<u4"),
    "sha1": (sha_rows[160], 5, ">u4"),
    "sha224": (sha_rows[224], 7, ">u4"),
    "sha256": (sha_rows[256], 8, ">u4"),
    "sha384": (sha_rows[384], 6, ">u8"),
    "sha512": (sha_rows[512], 8, ">u8"),
}


@pytest.mark.parametrize("case", CASES)
def test_each_message_of_every_padding_length_hashes_to_hashlibs_digest_on_every_device(case: str) -> None:
    run, count, order = CASES[case]
    data = np.random.default_rng(31).integers(0, 256, sum(LENGTHS), dtype=np.uint8)
    offsets = np.concatenate([[0], np.cumsum(LENGTHS)]).astype(np.int64)
    want = np.stack(
        [np.frombuffer(hashlib.new(case, data[a:b].tobytes()).digest(), order) for a, b in itertools.pairwise(offsets)]
    )
    for device in krn.devices():
        with device:
            out = np.zeros((len(LENGTHS), count), want.dtype.newbyteorder("="))
            run(data, offsets, out)
            np.testing.assert_array_equal(out, want, err_msg=f"{case} on {device}")
