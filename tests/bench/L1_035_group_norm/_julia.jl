# KernelBench level 1, problem 35 in Julia: group norm in two kernels, one threadgroup of 256 threads per (sample, group) row. A group
# is a contiguous run of its channels' planes, so the input is viewed as (channels per group * dim1 * dim2, groups, batch). The first
# kernel sums each row's values shifted by its first value, so the variance is the mean of the squares less the square of the mean.
# NumPy's C-order (batch, channel, dim1, dim2) is Julia's (dim2, dim1, channel, batch).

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
const GROUPS = 8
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

# The row of threadgroup g: group q and sample b, the group counting fastest.
row_of(g, groups) = (g % groups + 1, g ÷ groups + 1)

function moments_rows!(stats, x)
    tid = lid().x
    row, groups, _ = size(x)
    q, b = row_of(wid().x - 1, groups)
    part = shared(Float32, (WARPS,))
    shift = @inbounds x[1, q, b]
    s, sq = 0f0, 0f0
    for i in tid:THREADS:row
        d = @inbounds x[i, q, b] - shift
        s += d
        sq += d * d
    end
    shifted_mean = block_total(part, tid, s) / Float32(row)
    variance = block_total(part, tid, sq) / Float32(row) - shifted_mean * shifted_mean
    if tid == 1
        stats[1, q, b] = shift + shifted_mean
        stats[2, q, b] = 1f0 / sqrt(variance + EPS)
    end
    return nothing
end

function normalize_rows!(y, stats, x)
    tid = lid().x
    row, groups, _ = size(x)
    q, b = row_of(wid().x - 1, groups)
    mean, scale = @inbounds stats[1, q, b], stats[2, q, b]
    for i in tid:THREADS:row
        @inbounds y[i, q, b] = (x[i, q, b] - mean) * scale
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
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), plane * (features ÷ GROUPS), GROUPS, batch))
    Job(x, similar(x), similar(x, 2, GROUPS, batch))
end

function launch!(job::Job)
    groups = size(job.x, 2) * size(job.x, 3)
    launch(moments_rows!, THREADS, groups, job.stats, job.x)
    launch(normalize_rows!, THREADS, groups, job.y, job.stats, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
