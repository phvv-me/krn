import ast

COMPOSED = frozenset({"all", "any", "std", "var"})
LOAD = ast.Load()
PHYSICAL = ("block.", "cluster.", "grid.", "thread.", "warp.")
PRIVATE = "_krn_"
REDUCTIONS = frozenset({"argmax", "argmin", "max", "mean", "min", "sum"})
SHORT = 8
