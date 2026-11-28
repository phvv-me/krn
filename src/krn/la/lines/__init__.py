"""`normalize`, `softmax` and `log_softmax` over each line of a device tensor, a line being its trailing axes flattened
to one row, a view of contiguous storage.

`normalize` gives `(x - center) / scale` on each line, where `center` is a reduction of the line's values and `scale`
one of the moved values, each a function `f(x, axis, keepdims)` over a tile: `math.mean` and `partial(math.rms,
eps=1e-5)` make a layer norm, `math.rms` alone an RMS norm, `math.amin` and `math.ptp` map each line onto [0, 1], and
`la.norm` divides by the Euclidean norm. A line's length picks the schedule:

- a line of at most `TILE_LIMIT` values is held in a register tile, several lines a block, and the two functions run as
  written, so any reduction of the user's runs too: one read and one write of each value (`tile`);
- a longer line is cut into chunks, one block each, enough to fill the device (`chunks`). The first launch keeps each
  chunk's partials (`partials`), the second, one block a line, finishes the line's center and divisor from them with
  the chunk form of each function (`forms`, one struct a file), and the third writes each chunk, taking the chunks in
  reverse so that its first reads find in L2 the values the first launch read last: two reads and one write.

One read of a line gives every listed center and scale but one: the sum of squares about any center comes from the
shifted sums, and the extremes give the range and the largest distance. The mean magnitude about the mean needs the
mean first, so a long line refuses that pair. The softmaxes keep each chunk's online maximum and its sum of
exponentials, and write exp(x - max) / sum, or x - max - log(sum).

`normalize_rows` is the same family as one kernel over the rows of a matrix, with `center`, `by`, `reduce` and `then`
passed as functions: softmax, log softmax, the Lp norms and the layer, instance and group norms are its four parts (see
`rows`), and the plan, not the caller, picks a thread, a group, a block or chunks for the length of a row.

The import of `origin` and `unit` comes last on purpose. A submodule is also called `unit` (the chunk form of the
default scale), and importing it, which `forms` does, binds the name `unit` in this package to the module. Importing
the function after every other import makes `krn.la.lines.unit` the function, as `__all__` says.
"""

from .forms import Statistic
from .functions import log_softmax, normalize, softmax
from .rows import minus_log, normalize_rows, over_root, power, quotient, total
from .vector_norm import norm

# isort: split
from .defaults import origin, unit

__all__ = [
    "Statistic",
    "log_softmax",
    "minus_log",
    "norm",
    "normalize",
    "normalize_rows",
    "origin",
    "over_root",
    "power",
    "quotient",
    "softmax",
    "total",
    "unit",
]
