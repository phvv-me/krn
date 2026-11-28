"""Convolutions of rank 1 to 3, plain or transposed, grouped, strided, padded and dilated, as one family.

`Conv(stride=, padding=, dilation=, groups=, transposed=)(x, w)` takes PyTorch's layout and arguments. Every output
tile is a sum, over the kernel's taps, of matrix products of a weight tile (output channels by input channels) and an
input tile (input channels by output columns) read straight from the tensors, so a convolution runs on the matrix unit
as a product does, with no gathered copy. The tensors are viewed at rank 6, (images, groups, channels, depth, height,
width), so a lower rank is a size-1 depth or height and a channel tile never crosses a group. Along each spatial axis
the taps run in increasing input order, input index `o * scale + offset + f * dilation`, and read the weight's tap
`f`, or `k - 1 - f` for a transposed convolution, which is a plain one over the flipped kernel with its channels
swapped and its padding `(k - 1) * dilation - padding`. A tap whose input row lies outside reads nothing (the loop
bounds skip it), and the columns past either edge read as zero. A 1 x 1 kernel is one product over the flattened
pixels, and one group a channel (depthwise) is each channel's weight times its own input, with no product across them.
"""

from .conv import Conv

__all__ = ["Conv"]
