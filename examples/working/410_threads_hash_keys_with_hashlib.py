"""Non-cryptographic hashes on the card: a 64-bit mixer checked against Python integers, and an ordered chain of hashes

`splitmix64` mixes a 64-bit key into a 64-bit hash, and the oracle below computes the same steps with Python integers
and an explicit mask, so the card's result is checked by arithmetic that shares no code with the kernel. Every one of
the 1000 keys is compared with the oracle, and the 1000 hashes are distinct. `combine` chains field hashes in order.
The hashlib module gives it no external oracle, so this example checks what its docstring promises: the same chain
gives the same result every run, and swapping the fields changes every hash. The module wraps on purpose, which is why
its arithmetic is the plain operators, which wrap, and not the `checked_*` forms.

Milestone: 4
Topics: hashing, bit mixing, wrapping arithmetic, order sensitivity
Needs: 400_threads_update_memory_with_atomics
"""

import logging

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.hashlib import combine, splitmix64

log = logging.getLogger("410_threads_hash_keys_with_hashlib")
MASK = (1 << 64) - 1


def splitmix64_oracle(key: int) -> int:
    z = (key + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


@kernel
def mix(keys: Vector[T.u64], out: Vector[T.u64]) -> None:
    for i in items(keys.shape[0]):
        out[i] = splitmix64(keys[i])


@kernel
def chain(keys: Vector[T.u64], fields: Vector[T.u64], out: Vector[T.u64]) -> None:
    for i in items(keys.shape[0]):
        out[i] = combine(combine(T.u64(0), splitmix64(keys[i])), splitmix64(fields[i]))


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    keys = np.array([0, 1, 2**63, MASK], np.uint64)
    out = np.zeros_like(keys)
    mix[device](keys, out)
    expected = [splitmix64_oracle(int(key)) for key in keys]
    assert out.tolist() == expected, out
    log.info("%s splitmix64 of %s matches the integer oracle: %s", level, keys.tolist(), [hex(v) for v in expected])

    spread = np.arange(1000, dtype=np.uint64)
    out = np.zeros_like(spread)
    mix[device](spread, out)
    assert out.tolist() == [splitmix64_oracle(int(key)) for key in spread], "a hash differs from the oracle"
    assert np.unique(out).size == spread.size
    log.info("%s all 1000 small keys match the integer oracle and give 1000 distinct hashes", level)

    rng = np.random.default_rng(7)
    first = rng.integers(0, np.iinfo(np.uint64).max, 300, dtype=np.uint64, endpoint=True)
    second = rng.integers(0, np.iinfo(np.uint64).max, 300, dtype=np.uint64, endpoint=True)
    runs = []
    for keys_in, fields_in in ((first, second), (first, second), (second, first)):
        out = np.zeros_like(keys_in)
        chain[device](keys_in, fields_in, out)
        runs.append(out)
    assert runs[0].tolist() == runs[1].tolist(), "the same chain must give the same hashes"
    assert not np.any(runs[0] == runs[2]), "swapping the fields must change every chained hash"
    log.info("%s combine is deterministic and order sensitive over 300 chains", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
