LAYOUTS_KEPT = 4096
SPARES = 4
SPARE_BYTES = 1 << 24
SPARE_PAGE = 1 << 12
KEEP_BYTES = 1 << 28
KEEP_LIMIT = 256
FEW_THREADS = 1 << 28
"""A launch of at most this many threads has a plan of its own. There a thread's number times the items it walks stays
within 32 bits, so a loop over a tensor's items needs no 64-bit integer."""
