"""What the modules that split a kernel into steps read by name.

EMPTY: the function by which Python allocates an array between two launches.
MADE: a number, or an array of one, that a step returns.
ONCE: the index of a loop of one pass, which one thread runs.
WRITTEN: the kernels that stand for steps, by the name that the capture asks for."""

import ast

EMPTY = "_empty"
MADE = "_made"
ONCE = "_once"
WRITTEN: dict[str, ast.FunctionDef] = {}
