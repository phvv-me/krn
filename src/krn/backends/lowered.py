"""A checked kernel lowered for one target: the text a backend compiles and the options that change its meaning."""

from functools import cached_property
from hashlib import sha256
from typing import TYPE_CHECKING

from krn._internals.dataclass import value
from krn.facts.targets import Target

if TYPE_CHECKING:
    from krn.compiler.ir import Kernel


@value
class Lowered:
    """`lines` maps each line of `text` to the line of the source it came from, so errors name the user's file.
    `options` are the compile options that change what the text means; `key` hashes the target's architecture, the
    text, lines, options, digest and threads. `digest` is what a launch reads beside the text (`launch_digest`): NVVM
    text has no signedness, so u32 and i32 kernels print the same text under different ABIs, and only the digest tells
    their programs apart. `threads` is the threads per block the text was printed for, 0 when no block size shapes the
    text: a lane-tree reduction's order depends on it, so each block size is a program of its own. A cubin is for one
    architecture, so two targets never share a key even when their text is equal. `bound` holds the names the text binds
    at load, such as the exception classes its handlers use. `dynamic_shared` is the extern shared bytes a launch
    requests beyond the static arrays the text declares. `decisions` are the (what, value, why) rows of the choices the
    printer made for the text, such as each dot's route; they describe the text and do not key it."""

    kernel: Kernel
    target: Target
    text: str
    lines: tuple[int, ...] = ()
    options: tuple[str, ...] = ()
    bound: tuple[tuple[str, type[BaseException]], ...] = ()
    threads: int = 0
    digest: str = ""
    dynamic_shared: int = 0
    decisions: tuple[tuple[str, str, str], ...] = ()

    @cached_property
    def key(self) -> str:
        identity = (
            self.target.arch,
            self.text,
            self.lines,
            self.options,
            self.threads,
            self.digest,
            self.dynamic_shared,
        )
        return sha256(repr(identity).encode()).hexdigest()


def launch_digest(kernel: Kernel) -> str:
    """What a launch reads from the kernel beside its text, so a program cache keys it too: the parameter types with
    their signedness (u32 and i32 print the same NVVM), the tensors it writes and its error table."""
    errors = kernel.errors.digest if kernel.errors is not None else ""
    return sha256(repr((kernel.abi, sorted(kernel.written), errors)).encode()).hexdigest()
