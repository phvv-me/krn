"""The limits the runtime's devices share."""

TENSORS_IDLE = 8  # the idle tensor storage a device keeps per size: a loop that makes outputs afresh reuses a few
TENSORS_BUDGET = 2 << 30  # and at most 2 GiB of it in all, so a burst of large outputs is given back
LAYOUTS_KEPT = 4096  # the views of type and shape pairs a CUDA device keeps, so a grid of sizes builds each once
