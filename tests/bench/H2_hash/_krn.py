"""Hashing at scale in krn: `krn.hashlib`'s functions, one item per key, row or block, the rows and blocks passed
flat. A 64-bit hash is read back as its two 32-bit halves, low first, and a digest as its 32-bit words. The CRC
problem's seed is 0, the running value `crc` starts from."""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T
from krn.hashlib import IEEE, crc, md5, murmur3, sha, xxh, xxh_bytes


@kernel
def murmur3_keys(keys: Vector[T.u32], out: Vector[T.u32], seed: T.u32) -> None:
    for i in items(keys):
        out[i] = murmur3(keys[i], seed)


@kernel
def xxh_keys[W: T.uint](keys: Vector[W], out: Vector[W], seed: W) -> None:
    for i in items(keys):
        out[i] = xxh(keys[i], seed)


@kernel
def both_seeds(keys: Vector[T.u32], out: Matrix[T.u32], seed: T.u32) -> None:
    for i in items(keys):
        out[i, 0] = murmur3(keys[i], 0)
        out[i, 1] = xxh(keys[i], 0)
        out[i, 2] = murmur3(keys[i], seed)
        out[i, 3] = xxh(keys[i], seed)


@kernel
def xxh64_rows(rows: Vector[T.u8], out: Vector[T.u64], seed: T.u64) -> None:
    width = rows.shape[0] // out.shape[0]
    for i in items(out):
        out[i] = xxh_bytes(rows, i * width, (i + 1) * width, seed)


@kernel
def crc32_blocks(blocks: Vector[T.u8], out: Vector[T.u32]) -> None:
    width = blocks.shape[0] // out.shape[0]
    for i in items(out):
        out[i] = crc(blocks, i * width, (i + 1) * width, T.u32(IEEE))


@kernel
def md5_rows(rows: Vector[T.u8], out: Matrix[T.u32]) -> None:
    width = rows.shape[0] // out.shape[0]
    for i in items(out.shape[0]):
        for k, word in enumerate(md5(rows, i * width, (i + 1) * width)):
            out[i, k] = word


@kernel
def sha256_rows(rows: Vector[T.u8], out: Matrix[T.u32]) -> None:
    width = rows.shape[0] // out.shape[0]
    for i in items(out.shape[0]):
        for k, word in enumerate(sha(rows, i * width, (i + 1) * width, 256)):
            out[i, k] = word


VERSIONS = {
    "both_seeds": (both_seeds, T.u32, True, (4,)),
    "murmur3_32": (murmur3_keys, T.u32, True, ()),
    "xxh32": (xxh_keys, T.u32, True, ()),
    "xxh64": (xxh_keys, T.u64, True, ()),
    "xxh64_rows": (xxh64_rows, T.u64, True, ()),
    "crc32_blocks": (crc32_blocks, T.u32, False, ()),
    "md5_rows": (md5_rows, T.u32, False, (4,)),
    "sha256_rows": (sha256_rows, T.u32, False, (8,)),
}


@setup
def check(data, bench, device):
    with device:
        (x,) = data.inputs
        version, word, seeded, digest = VERSIONS[data.params["hash"]]
        out = krn.empty((len(x), *digest), dtype=word, device=device)
        if len(x):
            seeds = (data.params["seed"],) if seeded else ()
            bench(version)(krn.tensor(np.ascontiguousarray(x).reshape(-1), device=device), out, *seeds)
        hashes = out.numpy()
        data.check((hashes.view(np.uint32).reshape(len(x), 2) if word == T.u64 else hashes).astype(np.float64))
