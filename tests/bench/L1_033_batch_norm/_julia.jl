# KernelBench level 1, problem 33 in Julia: training-mode batch norm in three kernels, one threadgroup of 256 threads per (channel,
# sample) plane. The plane sums give each channel's mean once the batch partials are added, and the squared deviations against it
# give the variance. Reductions are SIMD-group shuffle trees with one partial per SIMD group (NVIDIA's "Faster Parallel Reductions on
# Kepler"). NumPy's C-order (batch, channel, dim1, dim2) is Julia's (dim1 * dim2, channel, batch), so each plane is a contiguous column.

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

# The total over the batch of one channel's per-plane values: each lane sums every THREADS-th sample, then the block reduces.
function channel_total(part, tid, partials, c)
    s = 0f0
    for b in tid:THREADS:size(partials, 2)
        s += @inbounds partials[c, b]
    end
    return block_total(part, tid, s)
end

# The plane of threadgroup g: channel c and sample b, the channel counting fastest.
plane_of(g, channels) = (g % channels + 1, g ÷ channels + 1)

function sum_planes!(sums, x)
    tid = lid().x
    plane, channels, _ = size(x)
    c, b = plane_of(wid().x - 1, channels)
    part = shared(Float32, (WARPS,))
    s = 0f0
    for p in tid:THREADS:plane
        s += @inbounds x[p, c, b]
    end
    total = block_total(part, tid, s)
    if tid == 1
        sums[c, b] = total
    end
    return nothing
end

function square_planes!(squares, sums, x)
    tid = lid().x
    plane, channels, batch = size(x)
    c, b = plane_of(wid().x - 1, channels)
    part = shared(Float32, (WARPS,))
    mean = channel_total(part, tid, sums, c) / Float32(plane * batch)
    q = 0f0
    for p in tid:THREADS:plane
        d = @inbounds x[p, c, b] - mean
        q += d * d
    end
    total = block_total(part, tid, q)
    if tid == 1
        squares[c, b] = total
    end
    return nothing
end

function normalize_planes!(y, squares, sums, x)
    tid = lid().x
    plane, channels, batch = size(x)
    c, b = plane_of(wid().x - 1, channels)
    part = shared(Float32, (WARPS,))
    n = Float32(plane * batch)
    mean = channel_total(part, tid, sums, c) / n
    scale = 1f0 / sqrt(channel_total(part, tid, squares, c) / n + EPS)
    for p in tid:THREADS:plane
        @inbounds y[p, c, b] = (x[p, c, b] - mean) * scale
    end
    return nothing
end

struct Job{X,P}
    x::X
    y::X
    sums::P
    squares::P
end

Job(work, constants::AbstractDict) = begin
    batch, features = parse(Int, constants["batch"]), parse(Int, constants["features"])
    plane = parse(Int, constants["dim1"]) * parse(Int, constants["dim2"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), plane, features, batch))
    Job(x, similar(x), similar(x, features, batch), similar(x, features, batch))
end

function launch!(job::Job)
    groups = length(job.sums)
    launch(sum_planes!, THREADS, groups, job.sums, job.x)
    launch(square_planes!, THREADS, groups, job.squares, job.sums, job.x)
    launch(normalize_planes!, THREADS, groups, job.y, job.squares, job.sums, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
