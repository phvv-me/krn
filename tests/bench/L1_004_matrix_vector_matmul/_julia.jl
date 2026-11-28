# KernelBench level 1, problem 4 in Julia: y = A @ x of a float32 M by K matrix and a K vector, one threadgroup of 256 threads per row.
# Each thread sums its strided columns of the row, and a shared-memory tree reduction merges the 256 partial sums, as in the softmax
# template. NumPy's C-order (M, K) is Julia's (K, M), so a row is a column and the threads read contiguous memory.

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

function matvec_rows!(y, a, x)
    row, tid = wid().x, lid().x
    ps = shared(Float32, (THREADS,))
    s = 0f0
    for c in tid:THREADS:size(a, 1)
        s += @inbounds a[c, row] * x[c]
    end
    ps[tid] = s
    sync()
    for h in (128, 64, 32, 16, 8, 4, 2, 1)
        if tid <= h
            ps[tid] += ps[tid + h]
        end
        sync()
    end
    if tid == 1
        y[row] = ps[1]
    end
    return nothing
end

struct Job{A,X,Y}
    a::A
    x::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    m, k = parse(Int, constants["m"]), parse(Int, constants["k"])
    a = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "a.bin")))), k, m))
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    Job(a, x, similar(x, Float32, m))
end

function launch!(job::Job)
    launch(matvec_rows!, THREADS, size(job.a, 2), job.y, job.a, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
