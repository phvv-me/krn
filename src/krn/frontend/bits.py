from .kernel import kernel


@kernel
def rotl(x, n):
    """Rotate an unsigned word left, modulo its bit width."""
    mask = x.dtype.bits - 1
    return (x << (n & mask)) | (x >> ((0 - n) & mask))


@kernel
def rotr(x, n):
    """Rotate an unsigned word right, modulo its bit width."""
    return rotl(x, 0 - n)


@kernel
def bitselect(mask, yes, no):
    """Select each bit of yes or no by the corresponding bit of mask."""
    return (mask & yes) | (~mask & no)


@kernel
def majority(a, b, c):
    """The bitwise majority of three words."""
    return (a & b) | ((a ^ b) & c)
