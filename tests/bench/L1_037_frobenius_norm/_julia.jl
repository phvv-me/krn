# KernelBench level 1, problem 37 in Julia: Frobenius norm normalization in two kernels over the whole tensor, read as one vector.
# The first has up to 1024 threadgroups of 256 threads, each summing the squares of a grid-stride share into one partial. The second
# rebuilds the total from the partials in every threadgroup, then writes x times its inverse norm. Reductions are SIMD-group shuffle
# trees (NVIDIA's "Faster Parallel Reductions on Kepler"), with no atomics, so the order is fixed. NumPy's C-order is Julia's vector.

share("backend", "device_shuffle_down")

const THREADS = 256
const WARPS = THREADS ÷ 32
const MAX_GROUPS = 1024

share("block_total")

function square_partials!(partials, x)
    tid = lid().x
    part = shared(Float32, (WARPS,))
    s = 0f0
    for i in (wid().x - 1) * THREADS + tid:size(partials, 1) * THREADS:length(x)
        v = @inbounds x[i]
        s += v * v
    end
    total = block_total(part, tid, s)
    if tid == 1
        partials[wid().x] = total
    end
    return nothing
end

function scale_by_norm!(y, partials, x)
    tid = lid().x
    part = shared(Float32, (WARPS,))
    s = 0f0
    for j in tid:THREADS:length(partials)
        s += @inbounds partials[j]
    end
    scale = 1f0 / sqrt(block_total(part, tid, s))
    for i in (wid().x - 1) * THREADS + tid:size(partials, 1) * THREADS:length(x)
        @inbounds y[i] = x[i] * scale
    end
    return nothing
end

struct Job{X,P}
    x::X
    y::X
    partials::P
end

Job(work, ::AbstractDict) = begin
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    Job(x, similar(x), similar(x, min(MAX_GROUPS, cld(length(x), THREADS))))
end

function launch!(job::Job)
    groups = length(job.partials)
    launch(square_partials!, THREADS, groups, job.partials, job.x)
    launch(scale_by_norm!, THREADS, groups, job.y, job.partials, job.x)
    return job
end

share("write_y")