"""The tile sizes of the convolution family's kernels."""

TILE = 64  # the output channels and the output columns (or pixels) of a product's tile
STEP = 16  # the input channels of one product step
ROWS = 8  # the output rows of a depthwise tile
