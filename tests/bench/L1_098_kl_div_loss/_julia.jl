# KernelBench level 1, problem 98 in Julia: the Kullback-Leibler divergence with batch-mean reduction, in two kernels with no atomics. Job
# normalizes the rows of predictions and targets to sum one outside the timed call, as the torch setup does. One threadgroup of 256
# threads per row adds the row's terms, a zero target adding nothing, and a SIMD-group shuffle tree reduces them. The second kernel divides
# the sum of the row terms by the batch size once. NumPy's C-order (batch, dim) is Julia's (dim, batch), so a row is a column.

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

# The reduction of v over the threadgroup with op, the same on every thread.
function block_reduce(op, part, tid, v)
    for d in (16, 8, 4, 2, 1)
        v = op(v, shfl_down(v, d))
    end
    sync()
    if (tid - 1) % 32 == 0
        part[(tid - 1) ÷ 32 + 1] = v
    end
    sync()
    total = @inbounds part[1]
    for k in 2:WARPS
        total = op(total, @inbounds part[k])
    end
    return total
end

function row_terms!(terms, p, t)
    tid, b = lid().x, wid().x
    dim = size(p, 1)
    part = shared(Float32, (WARPS,))
    s = 0f0
    for j in tid:THREADS:dim
        tj = @inbounds t[j, b]
        if tj > 0f0
            s += tj * (log(tj) - log(@inbounds p[j, b]))
        end
    end
    s = block_reduce(+, part, tid, s)
    if tid == 1
        @inbounds terms[b] = s
    end
    return nothing
end

function mean_rows!(y, terms, count)
    tid = lid().x
    part = shared(Float32, (WARPS,))
    s = 0f0
    for i in tid:THREADS:length(terms)
        s += @inbounds terms[i]
    end
    total = block_reduce(+, part, tid, s)
    if tid == 1
        y[1] = total / count
    end
    return nothing
end

struct Job{X,L,Y}
    p::X
    t::X
    terms::L
    y::Y
end

Job(work, constants::AbstractDict) = begin
    batch, dim = parse(Int, constants["batch"]), parse(Int, constants["dim"])
    input(name) = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", name * ".bin")))), dim, batch))
    p, t = (x ./ sum(x; dims=1) for x in (input("predictions"), input("targets")))
    Job(p, t, similar(p, batch), similar(p, 1))
end

function launch!(job::Job)
    launch(row_terms!, THREADS, length(job.terms), job.terms, job.p, job.t)
    launch(mean_rows!, THREADS, 1, job.y, job.terms, Float32(length(job.terms)))
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
