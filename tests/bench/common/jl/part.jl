# The phase r of group g: reduction rows are (input channel, reaching tap), padded to 16 rows with zero weights when no tap reaches the phase.
function part(axes::NTuple{3,Axis}, wf, r::NTuple{3,Int}, g::Int, ipg::Int, opg::Int)
    tw, th, td = (taps(axes[a], r[a]) for a in 1:3)
    xs = padded.(axes)
    lo = reach.(axes)
    kg = [(c, a, b, e) for c in 0:ipg - 1 for a in tw for b in th for e in td]
    tab = zeros(Int32, max(STEP, cld(length(kg), STEP) * STEP))
    wmat = zeros(Float32, length(tab), cld(opg, BLOCK) * BLOCK)
    for (i, (c, (tx, mx), (ty, my), (tz, mz))) in enumerate(kg)
        ch = g * ipg + c
        tab[i] = ch * prod(xs) + (lo[1] - mx) + xs[1] * (lo[2] - my) + xs[1] * xs[2] * (lo[3] - mz)
        wmat[i, 1:opg] = wf[tx + 1, ty + 1, tz + 1, :, ch + 1]
    end
    origins = ntuple(a -> origin(axes[a], r[a]), 3)
    sub = Sub(
        ntuple(a -> Int32(subgrid(axes[a], r[a])), 3),
        Int32.(origins),
        ntuple(a -> Int32(r[a] - axes[a].pd + axes[a].st * origins[a]), 3),
        ntuple(a -> Int32(axes[a].st), 3),
        Int32(g * opg),
        Int32(opg),
    )
    return Part(Dev(tab), Dev(wmat), sub)
end
