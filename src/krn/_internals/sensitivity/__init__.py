"""How much a native result moves when one factor of its execution changes: batch, tile, alignment, streams, library or
target. The measurement is private to krn: a study runs it on hardware, and no user-facing name is added.

The modules are the pieces of that measurement. `factors` and `variants` define the one-factor-at-a-time sweep,
`inputs` generates the input families that expose a difference, `differences` counts it in bits, absolute, relative
and ULP terms, and `estimate` states what a count of mismatches does and does not establish.
"""
