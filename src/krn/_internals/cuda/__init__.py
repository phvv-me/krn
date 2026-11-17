"""The cuda-python runtime: streams, events, device buffers, graphs, kernels and cubins over `cuda.core`.

This package is fenced: only the cuda-python backend imports it, and nothing in it imports numba, CuPy or torch. The
`native_*` modules name what the device library must provide, the `core_*` modules provide it through `cuda.core` and
the driver, and every other module holds krn's own semantics over that contract, so the tests run them against a fake
device on any host.
"""
