"""The versions of a function of `krn.math` that `method=` picks.

`approx` is the fastest one there is, within about 1%, and the default of most functions. `precise` is within a few
units of the type. `native` is the device's own function, which a device may lack for a type.
"""

from typing import Literal

type Method = Literal["native", "precise", "approx"]
VERSIONS: tuple[Method, ...] = ("native", "precise", "approx")
