# KernelBench level 1, problem 52 in Julia: the index of the minimum over the middle axis. One thread per output element scans the reduced
# axis in order and replaces its value and index only on a strictly smaller value, so a tie keeps the first index as torch.argmin does.
# NumPy's C-order (batch, dim1, dim2) is Julia's (dim2, dim1, batch). The output is a (dim2, batch) matrix of zero-based indices, as float32.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256

function argmin_dim1!(y, x)
    o = (wid().x - 1) * THREADS + lid().x
    if o <= length(y)
        j = (o - 1) % size(x, 1) + 1
        b = (o - 1) ÷ size(x, 1) + 1
        best = @inbounds x[j, 1, b]
        arg = 1
        for i in 2:size(x, 2)
            v = @inbounds x[j, i, b]
            if v < best
                best, arg = v, i
            end
        end
        @inbounds y[j, b] = Float32(arg - 1)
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
    launch(argmin_dim1!, THREADS, cld(length(job.y), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
