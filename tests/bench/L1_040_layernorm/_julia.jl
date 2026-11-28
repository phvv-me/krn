# KernelBench level 1, problem 40 in Julia: LayerNorm over each sample, split over up to 256 threadgroups of 256 threads (group
# (b - 1) * parts + p on one grid axis) so a long sample fills the device. Three kernels: group partial sums, centered squares against
# the mean each group rebuilds from the partials, and the normalize pass, or one kernel running all three when one group covers the
# sample. NumPy's C-order (batch, N) is Julia's (N, batch).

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
const PER_BLOCK = 4096  # the fewest values a group streams before a sample is split further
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

partials_total(part, tid, partials, b) = block_total(part, tid, tid <= size(partials, 1) ? @inbounds(partials[tid, b]) : 0f0)

function slice(partials)
    parts = size(partials, 1)
    g = wid().x - 1
    return g ÷ parts + 1, g % parts, parts
end

function sum_partials!(sums, x)
    tid = lid().x
    b, p, parts = slice(sums)
    part = shared(Float32, (WARPS,))
    s = 0f0
    for i in (p * THREADS + tid):(THREADS * parts):size(x, 1)
        s += @inbounds x[i, b]
    end
    total = block_total(part, tid, s)
    if tid == 1
        sums[p + 1, b] = total
    end
    return nothing
end

function square_partials!(squares, sums, x)
    tid = lid().x
    b, p, parts = slice(sums)
    part = shared(Float32, (WARPS,))
    mean = partials_total(part, tid, sums, b) / Float32(size(x, 1))
    q = 0f0
    for i in (p * THREADS + tid):(THREADS * parts):size(x, 1)
        d = @inbounds x[i, b] - mean
        q += d * d
    end
    total = block_total(part, tid, q)
    if tid == 1
        squares[p + 1, b] = total
    end
    return nothing
end

function normalize_sample!(y, squares, sums, x)
    tid = lid().x
    b, p, parts = slice(sums)
    part = shared(Float32, (WARPS,))
    nf = Float32(size(x, 1))
    mean = partials_total(part, tid, sums, b) / nf
    scale = 1f0 / sqrt(partials_total(part, tid, squares, b) / nf + EPS)
    for i in (p * THREADS + tid):(THREADS * parts):size(x, 1)
        @inbounds y[i, b] = (x[i, b] - mean) * scale
    end
    return nothing
end

function layernorm_rows!(y, x)
    b, tid = wid().x, lid().x
    n = size(x, 1)
    nf = Float32(n)
    part = shared(Float32, (WARPS,))
    s = 0f0
    for i in tid:THREADS:n
        s += @inbounds x[i, b]
    end
    mean = block_total(part, tid, s) / nf
    q = 0f0
    for i in tid:THREADS:n
        d = @inbounds x[i, b] - mean
        q += d * d
    end
    scale = 1f0 / sqrt(block_total(part, tid, q) / nf + EPS)
    for i in tid:THREADS:n
        @inbounds y[i, b] = (x[i, b] - mean) * scale
    end
    return nothing
end

struct Job{X,Y,P}
    x::X
    y::Y
    sums::P
    squares::P
end

Job(work, constants::AbstractDict) = begin
    batch = parse(Int, constants["batch"])
    sample = parse(Int, constants["features"]) * parse(Int, constants["dim1"]) * parse(Int, constants["dim2"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), sample, batch))
    parts = min(THREADS, cld(sample, PER_BLOCK))
    Job(x, similar(x), similar(x, parts, batch), similar(x, parts, batch))
end

function launch!(job::Job)
    groups = length(job.sums)
    if size(job.sums, 1) == 1
        launch(layernorm_rows!, THREADS, groups, job.y, job.x)
        return job
    end
    launch(sum_partials!, THREADS, groups, job.sums, job.x)
    launch(square_partials!, THREADS, groups, job.squares, job.sums, job.x)
    launch(normalize_sample!, THREADS, groups, job.y, job.squares, job.sums, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
