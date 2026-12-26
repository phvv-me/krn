"""This version has no compressed MLX operand."""

from kbench import setup
from kbench.plugin import NamedRefusal


@setup
def check(data, bench):
    raise NamedRefusal("unsupported: the MLX implementation needs a packed 2:4 product")
