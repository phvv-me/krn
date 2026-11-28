import linecache
from hashlib import sha256
from importlib.util import find_spec
from types import ModuleType
from typing import ClassVar


class TileStack:
    """The shared entry points of a DSL stack, as class methods so a test puts a fake stack in their place."""

    package: ClassVar[str]

    @classmethod
    def installed(cls) -> bool:
        try:
            return find_spec(cls.package) is not None
        except ModuleNotFoundError:
            return False

    @classmethod
    def devices(cls) -> int:
        """The NVIDIA devices visible to this process."""
        from ..cuda.cuda_core_stack import CUDACoreStack

        return CUDACoreStack.devices()


def load_text(text: str, name: str) -> ModuleType:
    """The module `name` that printed `text` defines, executed under a file name that `linecache` can read."""
    filename = f"<krn {name} {sha256(text.encode()).hexdigest()[:16]}>"
    linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
    module = ModuleType(name)
    exec(compile(text, filename, "exec"), module.__dict__)
    return module
