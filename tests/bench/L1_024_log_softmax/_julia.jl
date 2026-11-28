# KernelBench level 1, problem 24 in Julia: the log softmax of each row, one threadgroup of 256 threads per row. Each thread
# streams the row with a strided online maximum and sum, the threadgroup merges the pairs by a tree reduction, and a second
# pass writes x - max - log(sum exp(x - max)). Empty threads start at the finite float32 minimum, not -Inf, so the merge never
# forms exp(-Inf - -Inf). NumPy's C-order (rows, cols) is Julia's (cols, rows), so a row is a column.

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
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    shared(T, dims) = CuStaticSharedArray(T, dims)
    sync() = sync_threads()
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256
const LOWEST = -floatmax(Float32)

function log_softmax_rows!(y, x)
    row, tid = wid().x, lid().x
    cols = size(x, 1)
    ms = shared(Float32, (THREADS,))
    ss = shared(Float32, (THREADS,))
    m, s = LOWEST, 0f0
    for c in tid:THREADS:cols
        v = @inbounds x[c, row]
        mn = max(m, v)
        s = s * exp(m - mn) + exp(v - mn)
        m = mn
    end
    ms[tid] = m
    ss[tid] = s
    sync()
    for h in (128, 64, 32, 16, 8, 4, 2, 1)
        if tid <= h
            mn = max(ms[tid], ms[tid + h])
            ss[tid] = ss[tid] * exp(ms[tid] - mn) + ss[tid + h] * exp(ms[tid + h] - mn)
            ms[tid] = mn
        end
        sync()
    end
    mx, lse = ms[1], log(ss[1])
    for c in tid:THREADS:cols
        @inbounds y[c, row] = x[c, row] - mx - lse
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    rows, cols = parse(Int, constants["batch"]), parse(Int, constants["dim"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), cols, rows))
    Job(x, similar(x))
end

function launch!(job::Job)
    launch(log_softmax_rows!, THREADS, size(job.x, 2), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
