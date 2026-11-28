"""The gold standard of each example on each GPU platform, from gold.toml: the library implementation that the platform
ships for the op, with the reason the study gives. A GPU line's platform is its vendor, `nv` or `apple`; a CPU line has
no platform row, and its planned gold standard is the CPU route (NumPy), which the model names.
The gold language has no row of its own: it is a language already measured on the machine, and a `krn vs planned gold`
ratio is taken against it."""

import tomllib
from pathlib import Path

from .._values import value

GOLD = Path(__file__).with_name("gold.toml")


@value
class Gold:
    """The gold standard of an example on a platform: its language and the one-line reason the study gives."""

    language: str
    reason: str


class GoldTable:
    """The gold standard of every example and platform in gold.toml, by example and then platform."""

    def __init__(self, text: str) -> None:
        self.entries = {
            example: {platform: Gold(**raw) for platform, raw in platforms.items()}
            for example, platforms in tomllib.loads(text).items()
        }

    @classmethod
    def load(cls) -> GoldTable:
        """The table of the gold.toml beside this module."""
        return cls(GOLD.read_text())

    def of(self, example: str, vendor: str) -> Gold | None:
        """The gold standard of an example on the GPU platform `vendor` names (`nv` or `apple`), None where none
        is named."""
        return self.entries.get(example, {}).get(vendor)

    def platforms(self, example: str, language: str) -> list[str]:
        """The platforms on which `language` is the gold standard of an example."""
        return [platform for platform, gold in self.entries.get(example, {}).items() if gold.language == language]
