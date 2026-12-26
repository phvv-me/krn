"""
The size of a benchmark version: its kernel and its implementation, minimized and counted by the DeepSeek V4.1 and Kimi
K3.1 tokenizers at their pinned revisions, with the zstd bytes of the implementation as a check and its lexical count,
which needs neither the tokenizer packages nor their files and always exists.
"""

import functools
import math
from compression import zstd
from pathlib import Path

from ._values import value
from .minimize import reduce

try:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from tiktoken import Encoding
    from tiktoken.load import load_tiktoken_bpe
    from tokenizers import Tokenizer
except ImportError as error:
    _IMPORT_FAILURE: str | None = str(error)
else:
    _IMPORT_FAILURE = None

DEEPSEEK = (
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "1bae0e1088993b9b82de08f59de5be5a34e42170",
    "tokenizer.json",
)
KIMI = ("moonshotai/Kimi-K3.1-Pro", "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e", "tiktoken.model")
KIMI_PATTERN = "|".join(
    [
        r"""[\p{Han}]+""",
        (
            r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*"""
            r"""[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"""
        ),
        (
            r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+"""
            r"""[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"""
        ),
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)
ZSTD_LEVEL = 19
ZSTD_EMPTY = len(zstd.compress(b"", level=ZSTD_LEVEL))


@value
class Size:
    """The size of one minimized text: its DeepSeek V4.1 and Kimi K3.1 token counts and its line count. The size metric
    is their geometric mean (CONTRIBUTING rule 6), so it is never stored apart from its two counts."""

    deepseek: int
    kimi: int
    lines: int

    @property
    def geomean(self) -> float:
        """The size metric of the text: the geometric mean of its two tokenizer counts."""
        return math.sqrt(self.deepseek * self.kimi)


@value
class Tokens:
    """
    The size of one version file. The sizes and zstd bytes are None when the tokenizers are not installed or cannot run
    offline, and `unavailable` says why; the lexical count of the implementation always exists.
    """

    kernel: Size | None
    implementation: Size | None
    zstd_bytes: int | None
    lexical: int
    unavailable: str | None = None
    cyclomatic_kernel: int | None = None
    cyclomatic_implementation: int | None = None


def measure(path: Path) -> Tokens:
    """
    The size of one version file in the language its suffix names, as `minimize.reduce` leaves its kernel and its
    implementation. Both are counted by the two tokenizers and by their lines.
    """
    reduced = reduce(path)
    if (unavailable := _unavailable()) is not None:
        return Tokens(
            kernel=None,
            implementation=None,
            zstd_bytes=None,
            lexical=reduced.lexical,
            cyclomatic_kernel=reduced.cyclomatic_kernel,
            cyclomatic_implementation=reduced.cyclomatic_implementation,
            unavailable=unavailable,
        )
    return Tokens(
        kernel=_size(reduced.kernel),
        implementation=_size(reduced.implementation),
        zstd_bytes=len(zstd.compress(reduced.implementation.encode(), level=ZSTD_LEVEL)) - ZSTD_EMPTY,
        lexical=reduced.lexical,
        cyclomatic_kernel=reduced.cyclomatic_kernel,
        cyclomatic_implementation=reduced.cyclomatic_implementation,
    )


def size_geomean(size: Size | None) -> float | None:
    """The size metric of a text, None where it was not counted."""
    return None if size is None else size.geomean


def _unavailable() -> str | None:
    """Why the tokenizers cannot count, from a missing package or the offline Hugging Face cache; None when they can."""
    if _IMPORT_FAILURE is not None:
        return _IMPORT_FAILURE
    try:
        _tokenizers()
    except LocalEntryNotFoundError as error:
        return str(error)
    return None


@functools.cache
def _tokenizers() -> tuple[Tokenizer, Encoding]:
    """The DeepSeek and Kimi tokenizers at their pinned revisions, from the cache and never the network."""
    deepseek = Tokenizer.from_file(_cached(DEEPSEEK))
    ranks = load_tiktoken_bpe(_cached(KIMI))
    return deepseek, Encoding("kimi", pat_str=KIMI_PATTERN, mergeable_ranks=ranks, special_tokens={})


def _cached(file: tuple[str, str, str]) -> str:
    repo, revision, name = file
    return hf_hub_download(repo, name, revision=revision, local_files_only=True)


def _size(text: str) -> Size:
    """The DeepSeek and Kimi token counts and the line count of a minimized text."""
    deepseek, kimi = _tokenizers()
    return Size(
        deepseek=len(deepseek.encode(text, add_special_tokens=False).ids),
        kimi=len(kimi.encode_ordinary(text)),
        lines=len(text.splitlines()),
    )
