from dataclasses import dataclass, field
from hashlib import blake2b
from pathlib import Path
from time import perf_counter
from typing import Self

from ...debug import Artifact
from ...runtime.settings import current_settings
from .regions import Dispatches, Kernel
from .text import format_kernel
from .verify import problems


def kernel_stage(kernel: Kernel | Dispatches) -> str:
    """The stage a step's result is in: a kernel's own, and a dispatch plan's launches are legal."""
    return kernel.stage.value if isinstance(kernel, Kernel) else "legal"


@dataclass(slots=True)
class Steps:
    """The IL of one kernel after each step of its pipeline, to read what a pass did without reading device code.
    With `KRN_DEBUG_KEEP=steps` each step that changed the kernel writes `NN-<step>.il` under
    `<dump dir>/<kernel>.steps/`, so two files diff to one pass's work, and `steps.txt` lists every step with its
    milliseconds, whether it changed the kernel, what its stage's verifier finds in it (the problems themselves in
    `NN-<step>.problems`; a pass in the middle of the pipeline may leave some for a later pass), and the refusal that
    ended the pipeline when one did. The folder is that of the kernel's last build. Without the setting a step is
    one comparison."""

    folder: Path | None
    lines: list[str] = field(default_factory=list)
    last: bytes = b""
    since: float = field(default_factory=perf_counter)

    @classmethod
    def of(cls, kernel: str) -> Self:
        debug = current_settings().debug
        return cls(
            debug.dump_dir / f"{kernel}.steps" if debug.keep is not None and Artifact.STEPS in debug.keep else None
        )

    def __call__[K: Kernel | Dispatches](self, step: str, kernel: K) -> K:
        """Record `kernel` as what `step` left, and return it."""
        if self.folder is None:
            return kernel
        seconds = perf_counter() - self.since
        text = format_kernel(kernel)
        digest = blake2b(text.encode(), digest_size=8).digest()
        name = f"{len(self.lines):02d}-{step}"
        self.folder.mkdir(parents=True, exist_ok=True)
        found = problems(kernel, kernel.stage) if isinstance(kernel, Kernel) and digest != self.last else []
        if digest != self.last:
            (self.folder / f"{name}.il").write_text(text)
        if found:
            (self.folder / f"{name}.problems").write_text("\n".join(map(str, found)) + "\n")
        state = "changed" if digest != self.last else "same"
        self._line(
            f"{name:18} {seconds * 1e3:9.2f} ms  {state:8} {len(found)} problems in the {kernel_stage(kernel)} stage"
        )
        self.last, self.since = digest, perf_counter()
        return kernel

    def refused(self, reason: str) -> None:
        """Record the refusal that sent the kernel to the fallback path."""
        if self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
            self._line(f"refused after step {len(self.lines) - 1:02d}: {reason}")

    def _line(self, line: str) -> None:
        assert self.folder is not None
        self.lines.append(line)
        (self.folder / "steps.txt").write_text("\n".join(self.lines) + "\n")
