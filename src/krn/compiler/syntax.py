"""Syntax that the compiler writes for the user, which stands where the user's own stands."""

import ast


def located[N: ast.AST](made: N, origin: ast.AST) -> N:
    """`made` at the place of `origin`, with each part of it that has no place of its own."""
    return ast.fix_missing_locations(ast.copy_location(made, origin))


def spelled(text: str, origin: ast.AST) -> ast.expr:
    """The expression that `text` spells, every part of it at the place of `origin`."""
    made = ast.parse(text, mode="eval").body
    for part in ast.walk(made):
        ast.copy_location(part, origin)
    return made


def name_read(name: str) -> ast.Name:
    return ast.Name(name, ast.Load())


def name_set(name: str) -> ast.Name:
    return ast.Name(name, ast.Store())


def assign_to(name: str, value: ast.expr) -> ast.Assign:
    return ast.Assign([name_set(name)], value)


def call_to(name: str, *args: ast.expr) -> ast.Call:
    return ast.Call(name_read(name), list(args), [])


def shape_of(tensor: ast.expr, axis: int) -> ast.Subscript:
    """`tensor.shape[axis]`."""
    return ast.Subscript(ast.Attribute(tensor, "shape", ast.Load()), ast.Constant(axis), ast.Load())


def all_of(tensor: ast.expr) -> ast.Subscript:
    """`tensor[:]`, the whole of what `tensor` names, at its place."""
    return located(ast.Subscript(tensor, ast.Slice(), ast.Load()), tensor)
