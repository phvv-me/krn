"""The four precisions of one accumulation, each named apart."""

import numpy as np

from krn._internals.dataclass import value

SUPPORTED = frozenset(np.dtype(dtype) for dtype in (np.float16, np.float32, np.float64))


@value
class Model:
    """How one accumulation rounds, with each step's dtype named.

    input: the dtype the observed inputs are stored in.
    arithmetic: the dtype each addition is computed in; leaves are cast to it once, before any addition.
    storage: the dtype each partial sum is rounded to before the next addition uses it.
    output: the dtype the root is rounded to; the observed outputs are stored in it.
    """

    input: np.dtype
    arithmetic: np.dtype
    storage: np.dtype
    output: np.dtype

    def __post_init__(self) -> None:
        for name, dtype in (
            ("input", self.input),
            ("arithmetic", self.arithmetic),
            ("storage", self.storage),
            ("output", self.output),
        ):
            if np.dtype(dtype) not in SUPPORTED:
                names = ", ".join(sorted(str(dtype) for dtype in SUPPORTED))
                raise ValueError(f"the {name} dtype {dtype} is not modeled; the replay supports {names}")
