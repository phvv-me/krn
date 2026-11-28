out_extent(a::Axis) = (a.n - 1) * a.st - 2 * a.pd + a.dil * (a.k - 1) + a.op + 1
# Input offset of the furthest tap, the padding the input needs in front.
reach(a::Axis) = ((a.k - 1) * a.dil) ÷ a.st
# Sub-grid position of the first output of phase r that is at or after zero.
origin(a::Axis, r) = cld(a.pd - r, a.st)
# Sub-grid positions of phase r whose outputs lie inside the output extent.
subgrid(a::Axis, r) = max(0, fld(out_extent(a) - 1 + a.pd - r, a.st) - origin(a, r) + 1)
# Taps reaching phase r, each with its input offset m from the phase's first position.
taps(a::Axis, r) = [(t, (t * a.dil) ÷ a.st) for t in 0:a.k - 1 if (t * a.dil) % a.st == r]
# Padded input extent: the reach in front, then the furthest sub-grid position of any phase.
padded(a::Axis) = reach(a) + max(a.n, maximum(origin(a, r) + subgrid(a, r) for r in 0:a.st - 1))
