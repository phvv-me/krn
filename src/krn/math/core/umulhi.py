from ._base import operation, u32


@operation
def umulhi(x: u32, y: u32) -> u32:
    """The high 32 bits of the unsigned product of x and y, as CUDA's __umulhi, from 16-bit halves."""
    x0 = x & 65535
    x1 = x >> 16
    y0 = y & 65535
    y1 = y >> 16
    p00 = x0 * y0
    p01 = x0 * y1
    p10 = x1 * y0
    p11 = x1 * y1
    middle = (p00 >> 16) + (p01 & 65535) + (p10 & 65535)
    return p11 + (p01 >> 16) + (p10 >> 16) + (middle >> 16)
