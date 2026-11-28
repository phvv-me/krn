# KernelBench level 1, problem 34 in Julia: instance norm, one (sample, channel) plane per threadgroup of 256 threads, in two kernels.
# The first reads each plane once and sums the values shifted by its first value, so the variance is the mean of the squares less
# the square of the mean, without cancellation. Reductions are SIMD-group shuffle trees (NVIDIA's "Faster Parallel Reductions on Kepler").
# The second reads each plane again and writes it normalized. NumPy's C-order (batch, channel, dim1, dim2) is Julia's (dim1 * dim2, channel, batch).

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
const EPS = 1f-5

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

# The plane of threadgroup g: channel c and sample b, the channel counting fastest.
plane_of(g, channels) = (g % channels + 1, g ÷ channels + 1)

function moments_planes!(stats, x)
    tid = lid().x
    plane, channels, _ = size(x)
    c, b = plane_of(wid().x - 1, channels)
    part = shared(Float32, (WARPS,))
    shift = @inbounds x[1, c, b]
    s, q = 0f0, 0f0
    for p in tid:THREADS:plane
        d = @inbounds x[p, c, b] - shift
        s += d
        q += d * d
    end
    shifted_mean = block_total(part, tid, s) / Float32(plane)
    variance = block_total(part, tid, q) / Float32(plane) - shifted_mean * shifted_mean
    if tid == 1
        stats[1, c, b] = shift + shifted_mean
        stats[2, c, b] = 1f0 / sqrt(variance + EPS)
    end
    return nothing
end

function normalize_planes!(y, stats, x)
    tid = lid().x
    plane, channels, _ = size(x)
    c, b = plane_of(wid().x - 1, channels)
    mean, scale = @inbounds stats[1, c, b], stats[2, c, b]
    for p in tid:THREADS:plane
        @inbounds y[p, c, b] = (x[p, c, b] - mean) * scale
    end
    return nothing
end

struct Job{X,S}
    x::X
    y::X
    stats::S
end

Job(work, constants::AbstractDict) = begin
    batch, features = parse(Int, constants["batch"]), parse(Int, constants["features"])
    plane = parse(Int, constants["dim1"]) * parse(Int, constants["dim2"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), plane, features, batch))
    Job(x, similar(x), similar(x, 2, features, batch))
end

function launch!(job::Job)
    groups = size(job.x, 2) * size(job.x, 3)
    launch(moments_planes!, THREADS, groups, job.stats, job.x)
    launch(normalize_planes!, THREADS, groups, job.y, job.stats, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
