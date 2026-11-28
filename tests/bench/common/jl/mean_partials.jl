function mean_partials!(y, partials, count)
    tid = lid().x
    part = shared(Float32, (WARPS,))
    s = 0f0
    for i in tid:THREADS:length(partials)
        s += @inbounds partials[i]
    end
    total = block_total(part, tid, s)
    if tid == 1
        y[1] = total / count
    end
    return nothing
end

struct Job{X,P}
    p::X
    t::X
    y::X
    partials::P
end

Job(work, ::AbstractDict) = begin
    p = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "predictions.bin")))))
    t = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "targets.bin")))))
    Job(p, t, similar(p, 1), similar(p, min(MAX_GROUPS, cld(length(p), THREADS))))
end
