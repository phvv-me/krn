import ast

BULK_ALIGNMENT = 16
BULK_COPY = "bulk.copy"
COMPOSED = frozenset({"all", "any", "std", "var"})
LOAD = ast.Load()
PHYSICAL = ("block.", "grid.", "thread.", "warp.")
PRIVATE = "_krn_"
REDUCTIONS = frozenset({"argmax", "argmin", "max", "mean", "min", "sum"})
SHARED_ALIGNMENT = 16
SHORT = 8
