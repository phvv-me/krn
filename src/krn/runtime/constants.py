TENSORS_BUDGET = 2 << 30
LAYOUTS_KEPT = 4096
# The fewest buffers of one size a device keeps from dead tensors of its default stream for the next tensor of that
# size, and the largest size it keeps and the bytes a smaller size's buffers may hold: a library call's output then
# costs no trip to the driver's pool. A buffer counts as at least `SPARE_PAGE` of those bytes.
SPARES = 4
SPARE_BYTES = 1 << 24
SPARE_PAGE = 1 << 12
