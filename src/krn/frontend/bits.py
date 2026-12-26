from ..types import uint
from .kernel import kernel


@kernel
def rotl[U: uint](x: U, n: U | int) -> U:
    """Rotate an unsigned word left, modulo its bit width."""
    mask = x.dtype.bits - 1
    return (x << (n & mask)) | (x >> ((0 - n) & mask))


@kernel
def rotr[U: uint](x: U, n: U | int) -> U:
    """Rotate an unsigned word right, modulo its bit width."""
    return rotl(x, 0 - n)


@kernel
def bitselect[U: uint](mask: U, yes: U, no: U) -> U:
    """Select each bit of yes or no by the corresponding bit of mask."""
    return (mask & yes) | (~mask & no)


@kernel
def majority[U: uint](a: U, b: U, c: U) -> U:
    """The bitwise majority of three words."""
    return (a & b) | ((a ^ b) & c)
