"""Correctness folder F7 (packed float words) in krn: a bit-for-bit copy of f16x2 and bf16x2 words, over the words of
common.py. Metal has no type name for a half or bfloat2 argument, so apple_m4 refuses each copy by name: those items are
skipped as unsupported with the refusal in the reason, never as a pass. The copies that run are checked exactly."""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import TargetError


@kernel
def copy_f16x2(words: Vector[T.f16x2], out: Vector[T.f16x2]) -> None:
    for i in items(words.shape[0]):
        out[i] = words[i]


@kernel
def copy_bf16x2(words: Vector[T.bf16x2], out: Vector[T.bf16x2]) -> None:
    for i in items(words.shape[0]):
        out[i] = words[i]


COPIES = (("f16x2", copy_f16x2, T.f16x2), ("bf16x2", copy_bf16x2, T.bf16x2))


def _copy(source, outs, device):
    for (_, kernel_fn, _), out in zip(COPIES, outs, strict=True):
        kernel_fn[device](source, out)


def _refuse(source, words, device):
    """Launch each copy alone, so every refused copy is named, check the copies that ran, and raise the refusal."""
    copied, refused = [], []
    for name, kernel_fn, word_type in COPIES:
        out = krn.empty(words.size, dtype=word_type, device=device)
        try:
            kernel_fn[device](source, out)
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


@setup
def check(data, bench, device):
    (codes,) = data.inputs
    partners = (codes.astype(np.uint32) * 40503) & 0xFFFF
    words = codes.astype(np.uint32) | (partners << 16)
    source = krn.tensor(words, device=device)
    outs = [krn.empty(codes.size, dtype=word_type, device=device) for _, _, word_type in COPIES]
    try:
        bench(_copy)(source, outs, device)
    except TargetError as error:
        if "is not available on" not in str(error):
            raise
        _refuse(source, words, device)
    data.check(np.stack([out.numpy().astype(np.float64) for out in outs], axis=1))
