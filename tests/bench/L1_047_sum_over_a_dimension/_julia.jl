# KernelBench level 1, problem 47 in Julia: the sum over the middle axis, kept as an axis of length one. One thread per output
# element and a serial fold over the reduced axis. NumPy's C-order (batch, dim1, dim2) is Julia's (dim2, dim1, batch), so the
# reduced axis is the second one and the output is a (dim2, batch) matrix whose bytes are the C-order (batch, 1, dim2).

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

function sum_dim1!(y, x)
    o = (wid().x - 1) * THREADS + lid().x
    if o <= length(y)
        j = (o - 1) % size(x, 1) + 1
        b = div(o - 1, size(x, 1)) + 1
        acc = 0f0
        for i in 1:size(x, 2)
            acc += @inbounds x[j, i, b]
        end
        @inbounds y[o] = acc
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    batch, dim1, dim2 = parse(Int, constants["batch"]), parse(Int, constants["dim1"]), parse(Int, constants["dim2"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), dim2, dim1, batch))
    Job(x, similar(x, Float32, dim2, batch))
end

function launch!(job::Job)
    launch(sum_dim1!, THREADS, cld(length(job.y), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
