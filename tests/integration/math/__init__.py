"""The math table: every function of `krn.math` in every number type, measured on every device against an oracle.

`cells` generates the kernel of a cell, `oracles` says what each function should give, `measure` writes one record a
cell (its route, its error in units of the last place, or its named refusal), and `test_cells` holds each cell to the
bound recorded for it.
"""
