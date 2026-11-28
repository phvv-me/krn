# KernelBench level 1, problem 96 in Julia: the smooth L1 (Huber) loss with beta 1, in two kernels with no atomics. Each threadgroup of 256
# threads walks a grid-stride share of the elements, adding the Huber term of each difference, and SIMD-group shuffle trees give the
# group's partial (NVIDIA's "Faster Parallel Reductions on Kepler"). One threadgroup then sums the partials and divides by the element
# count once. Element i of the predictions pairs with element i of the targets.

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

# The smooth L1 term with beta 1: half the square below one, the magnitude less a half at or above it.
@inline huber(d) = abs(d) < 1f0 ? 0.5f0 * d * d : abs(d) - 0.5f0

function huber_partials!(partials, p, t)
    tid = lid().x
    part = shared(Float32, (WARPS,))
    s = 0f0
    for i in (wid().x - 1) * THREADS + tid:length(partials) * THREADS:length(p)
        s += huber(@inbounds p[i] - t[i])
    end
    total = block_total(part, tid, s)
    if tid == 1
        partials[wid().x] = total
    end
    return nothing
end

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

function launch!(job::Job)
    groups = length(job.partials)
    launch(huber_partials!, THREADS, groups, job.partials, job.p, job.t)
    launch(mean_partials!, THREADS, 1, job.y, job.partials, Float32(length(job.p)))
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
