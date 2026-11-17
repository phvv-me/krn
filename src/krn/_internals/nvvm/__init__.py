"""The NVVM IR printer: krn's checked IR as LLVM text that libNVVM 13.5 compiles, in the opaque-pointer dialect with the
NVPTX DataLayout (trial 135, 2026-11-06).

Only the cuda-python backend imports this package, and it writes no C or C++. llvmlite parses and verifies the text on
the Mac; libNVVM and the cards run it in the manager's hardware rounds.
"""
