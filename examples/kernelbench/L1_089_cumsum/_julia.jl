# KernelBench level 1, problem 89 in Julia: the prefix sum of each row, one threadgroup of 256 threads per row. Each 256-element
# chunk is an inclusive scan in threadgroup memory (Hillis and Steele, 8 steps), and the chunk total carries into the next one.
# NumPy's C-order (batch, length) is Julia's (length, batch), so a row is a column.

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

function cumsum_rows!(y, x)
    b, tid = wid().x, lid().x
    n = size(x, 1)
    buf = shared(Float32, (THREADS,))
    carry = 0f0
    for c0 in 0:THREADS:n - 1
        i = c0 + tid
        buf[tid] = i <= n ? x[i, b] : 0f0
        sync()
        offset = 1
        while offset < THREADS
            add = tid > offset ? buf[tid - offset] : 0f0
            sync()
            buf[tid] = buf[tid] + add
            sync()
            offset *= 2
        end
        if i <= n
            y[i, b] = buf[tid] + carry
        end
        carry += buf[THREADS]
        sync()
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    batch, len = parse(Int, constants["batch"]), parse(Int, constants["length"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), len, batch))
    Job(x, similar(x))
end

function launch!(job::Job)
    launch(cumsum_rows!, THREADS, size(job.x, 2), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
