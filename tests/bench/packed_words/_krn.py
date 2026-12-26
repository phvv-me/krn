"""The lanes of packed words in krn: `math.unpack` of a word, each lane converted to float32 by its store, and
`math.pack` of the lanes back into a word; of the float words a plain copy, which each target takes or refuses by name.
"""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from tests.bench.packed_words.common import LANES, words_of


@kernel
def unpack_u8x4(
    words: Vector[T.u8x4],
    a: Vector[T.f32],
    b: Vector[T.f32],
    c: Vector[T.f32],
    d: Vector[T.f32],
    repacked: Vector[T.u8x4],
) -> None:
    for i in items(words):
        p, q, r, s = math.unpack(words[i])
        a[i] = p
        b[i] = q
        c[i] = r
        d[i] = s
        repacked[i] = math.pack(p, q, r, s)


@kernel
def unpack_i8x4(
    words: Vector[T.i8x4],
    a: Vector[T.f32],
    b: Vector[T.f32],
    c: Vector[T.f32],
    d: Vector[T.f32],
    repacked: Vector[T.i8x4],
) -> None:
    for i in items(words):
        p, q, r, s = math.unpack(words[i])
        a[i] = p
        b[i] = q
        c[i] = r
        d[i] = s
        repacked[i] = math.pack(p, q, r, s)


@kernel
def unpack_u16x2(words: Vector[T.u16x2], a: Vector[T.f32], b: Vector[T.f32], repacked: Vector[T.u16x2]) -> None:
    for i in items(words):
        p, q = math.unpack(words[i])
        a[i] = p
        b[i] = q
        repacked[i] = math.pack(p, q)


@kernel
def unpack_i16x2(words: Vector[T.i16x2], a: Vector[T.f32], b: Vector[T.f32], repacked: Vector[T.i16x2]) -> None:
    for i in items(words):
        p, q = math.unpack(words[i])
        a[i] = p
        b[i] = q
        repacked[i] = math.pack(p, q)


UNPACKS = {
    "quads": ((unpack_u8x4, T.u8x4), (unpack_i8x4, T.i8x4)),
    "pairs": ((unpack_u16x2, T.u16x2), (unpack_i16x2, T.i16x2)),
}


def _unpack(kernels, source, outs, device):
    with device:
        for (kernel_fn, _), columns in zip(kernels, outs, strict=True):
            kernel_fn(source, *columns)


@kernel
def copy_f16x2(words: Vector[T.f16x2], out: Vector[T.f16x2]) -> None:
    for i in items(words):
        out[i] = words[i]


@kernel
def copy_bf16x2(words: Vector[T.bf16x2], out: Vector[T.bf16x2]) -> None:
    for i in items(words):
        out[i] = words[i]


COPIES = (("f16x2", copy_f16x2, T.f16x2), ("bf16x2", copy_bf16x2, T.bf16x2))


def _copy(source, outs, device):
    with device:
        for (_, kernel_fn, _), out in zip(COPIES, outs, strict=True):
            kernel_fn(source, out)


def _refuse(source, words, device):
    """Launch each copy alone, so every refused copy is named, check the copies that ran, and raise the refusal."""
    with device:
        copied, refused = [], []
        for name, kernel_fn, word_type in COPIES:
            out = krn.empty(words.size, dtype=word_type, device=device)
            try:
                kernel_fn(source, out)
            except TargetError as error:
                if "is not available on" not in str(error):
                    raise
                refused.append(f"{name} ({error.reason.rstrip('.')})")
                continue
            copied.append(out.numpy().astype(np.float64))
        for column in copied:
            np.testing.assert_array_equal(column, words.astype(np.float64), err_msg=f"copies on {device.target.arch}")
        raise NamedRefusal(
            f"unsupported on {device.target.arch}: krn refuses the copy by name for {', '.join(refused)}; the copies "
            "that ran returned every word bit for bit"
        )


def check_floats(data, bench, device, words):
    source = krn.tensor(words, device=device)
    outs = [krn.empty(words.size, dtype=word_type, device=device) for _, _, word_type in COPIES]
    try:
        bench(_copy)(source, outs, device)
    except TargetError as error:
        if "is not available on" not in str(error):
            raise
        _refuse(source, words, device)
    data.check(np.stack([out.numpy().astype(np.float64) for out in outs], axis=1))


@setup
def check(data, bench, device):
    (codes,), kind = data.inputs, data.params["kind"]
    words = words_of(codes, kind)
    if kind == "floats":
        check_floats(data, bench, device, words)
        return
    source, kernels = krn.tensor(words, device=device), UNPACKS[kind]
    types = [(*[T.f32] * LANES[kind], word_type) for _, word_type in kernels]
    outs = [[krn.empty(words.size, dtype=t, device=device) for t in columns] for columns in types]
    bench(_unpack)(kernels, source, outs, device)
    data.check(np.stack([out.numpy() for columns in outs for out in columns], axis=1).astype(np.float64))
