"""Hashes on the card: a 64-bit mixer checked against Python integers, an ordered chain, and SHA-256, SHA-512 and MD5

`splitmix64` mixes a 64-bit key into a 64-bit hash, and the oracle below computes the same steps with Python integers
and an explicit mask, so the card's result is checked by arithmetic that shares no code with the kernel. Every one of
the 1000 keys is compared with the oracle, and the 1000 hashes are distinct. `combine` chains field hashes in order.
The hashlib module gives it no external oracle, so this example checks what its docstring promises: the same chain
gives the same result every run, and swapping the fields changes every hash. The module wraps on purpose, which is why
its arithmetic is the plain operators, which wrap, and not the `checked_*` forms.

The digests hash one message of a packed buffer a thread, from its offset to the next. `sha` is one function of the
digest's bits: `sha_each[256]` keys 256 into the kernel and returns the eight words whose big-endian bytes in order are
the digest Python's `hashlib.sha256` gives, and `sha_each[512]` runs the same construction, `merkle_damgard`, on 64-bit
words. `md5` returns the four words whose little-endian bytes are MD5's. The messages take every path of the padding:
the empty one, one byte, 55 and 56 bytes on either side of the length field's room in a 64-byte block, a whole block
and a long one. MD5 and SHA-1 are broken as cryptographic hashes and serve checksums and compatibility.

Milestone: 4
Topics: hashing, bit mixing, wrapping arithmetic, order sensitivity, cryptographic digests, Merkle-Damgard padding
Needs: 400_threads_update_memory_with_atomics
"""

import hashlib
import itertools
import logging

import numpy as np

import krn
from krn import Matrix, T, items, kernel
from krn.hashlib import combine, md5, sha, splitmix64

MESSAGES = [b"", b"a", b"x" * 55, b"y" * 56, bytes(range(64)), "krn \N{SNAKE} hashes".encode(), bytes(1000)]
MASK = (1 << 64) - 1
log = logging.getLogger("410_threads_hash_keys_with_hashlib")


def splitmix64_oracle(key: int) -> int:
    z = (key + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


@kernel
def mix(keys: T.vu64, out: T.vu64) -> None:
    for i in items(keys):
        out[i] = splitmix64(keys[i])


@kernel
def chain(keys: T.vu64, fields: T.vu64, out: T.vu64) -> None:
    for i in items(keys):
        out[i] = combine(combine(0, splitmix64(keys[i])), splitmix64(fields[i]))


@kernel
def sha_each[W: T.uint](data: T.vu8, offsets: T.vi64, out: Matrix[W], bits=256) -> None:
    for m in items(out.shape[0]):
        for k, word in enumerate(sha(data, offsets[m], offsets[m + 1], bits)):
            out[m, k] = word


@kernel
def md5_each(data: T.vu8, offsets: T.vi64, out: T.mu32) -> None:
    for m in items(out.shape[0]):
        for k, word in enumerate(md5(data, offsets[m], offsets[m + 1])):
            out[m, k] = word


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    keys = np.array([0, 1, 2**63, MASK], np.uint64)
    out = np.zeros_like(keys)
    mix(keys, out)
    expected = [splitmix64_oracle(int(key)) for key in keys]
    assert out.tolist() == expected, out
    log.info("%s splitmix64 of %s matches the integer oracle: %s", level, keys.tolist(), [hex(v) for v in expected])

    spread = np.arange(1000, dtype=np.uint64)
    out = np.zeros_like(spread)
    mix(spread, out)
    assert out.tolist() == [splitmix64_oracle(int(key)) for key in spread], "a hash differs from the oracle"
    assert np.unique(out).size == spread.size
    log.info("%s all 1000 small keys match the integer oracle and give 1000 distinct hashes", level)

    rng = np.random.default_rng(7)
    first = rng.integers(0, np.iinfo(np.uint64).max, 300, dtype=np.uint64, endpoint=True)
    second = rng.integers(0, np.iinfo(np.uint64).max, 300, dtype=np.uint64, endpoint=True)
    runs = []
    for keys_in, fields_in in ((first, second), (first, second), (second, first)):
        out = np.zeros_like(keys_in)
        chain(keys_in, fields_in, out)
        runs.append(out)
    assert runs[0].tolist() == runs[1].tolist(), "the same chain must give the same hashes"
    assert not np.any(runs[0] == runs[2]), "swapping the fields must change every chained hash"
    log.info("%s combine is deterministic and order sensitive over 300 chains", level)

    data = np.frombuffer(b"".join(MESSAGES), np.uint8)
    offsets = np.array([0, *itertools.accumulate(len(m) for m in MESSAGES)], np.int64)
    for run, name, words, order in (
        (sha_each[256], "sha256", (8, np.uint32), ">"),
        (sha_each[512], "sha512", (8, np.uint64), ">"),
        (md5_each, "md5", (4, np.uint32), "<"),
    ):
        out = np.zeros((len(MESSAGES), words[0]), words[1])
        run(data, offsets, out)
        digests = [row.astype(np.dtype(words[1]).newbyteorder(order)).tobytes().hex() for row in out]
        assert digests == [hashlib.new(name, m).hexdigest() for m in MESSAGES], digests
        log.info("%s %s of %d messages matches hashlib, the empty one %s", level, name, len(MESSAGES), digests[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
