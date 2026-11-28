"""The transforms that derive a language's version from another language's file, so no file repeats a version with
one call added. A transform takes the callable a version benches and returns the one the derived version times."""

from collections.abc import Callable

import torch

from .plugin import NamedRefusal

# Inductor's Metal backend has no float8 dtype: the compile raises this KeyError (torch 2.15, M4 Pro, 2026-11-24)
METAL_FP8 = "KeyError: torch.float8_e4m3fn"


def torch_compile[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """The torch version compiled by Inductor at the strongest setting that keeps its launches.

    The setting keeps each call's launches its own: autotuned kernels, one graph a shape (`dynamic=False`), and no CUDA
    graph, so a call pays its host cost as every other language's does. The compile runs at the version's first call,
    outside the timed series. A compile the Metal backend refuses for float8 reads as that refusal; the `try` costs a
    timed call nothing when nothing raises."""
    compiled = torch.compile(fn, mode="max-autotune-no-cudagraphs", dynamic=False)

    def call(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return compiled(*args, **kwargs)
        except RuntimeError as error:  # Inductor's errors are RuntimeErrors; any other one is raised again
            if METAL_FP8 not in str(error):
                raise
            raise NamedRefusal("unsupported: torch.compile's Metal backend has no float8_e4m3fn dtype") from error

    return call
