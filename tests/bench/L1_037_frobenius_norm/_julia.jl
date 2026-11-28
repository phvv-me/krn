# KernelBench level 1, problem 37 in Julia: Frobenius norm normalization in two kernels over the whole tensor, read as one vector.
# The first has up to 1024 threadgroups of 256 threads, each summing the squares of a grid-stride share into one partial. The second
# rebuilds the total from the partials in every threadgroup, then writes x times its inverse norm. Reductions are SIMD-group shuffle
# trees (NVIDIA's "Faster Parallel Reductions on Kepler"), with no atomics, so the order is fixed. NumPy's C-order is Julia's vector.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    shared(T, dims) = MtlThreadGroupArray(T, dims)
    sync() = threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    shfl_down(v, d) = simd_shuffle_down(v, d)
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    shared(T, dims) = CuStaticSharedArray(T, dims)
    sync() = sync_threads()
    shfl_down(v, d) = shfl_down_sync(0xffffffff, v, d)
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256
const WARPS = THREADS ÷ 32
const MAX_GROUPS = 1024

function block_total(part, tid, v)
    for d in (16, 8, 4, 2, 1)
        v += shfl_down(v, d)
    end
    sync()
    if (tid - 1) % 32 == 0
        part[(tid - 1) ÷ 32 + 1] = v
    end
    sync()
    total = 0f0
    for k in 1:WARPS
        total += @inbounds part[k]
    end
    return total
end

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

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
