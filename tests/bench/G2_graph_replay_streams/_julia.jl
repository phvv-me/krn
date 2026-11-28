# Correctness folder G2 in Julia: the chain (2x + 1)^2 as two kernels, the affine map into a device buffer and then its square, each
# element rounded to float32 once per operation. Metal.jl exposes no graph capture here, so the replay is the two launches enqueued
# again on one stream, the plain idiom of the Mojo version, and the stream order the folder checks is the order of that stream.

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

function affine!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = 2f0 * x[i] + 1f0
    end
    return nothing
end

function square!(z, y)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(y)
        @inbounds z[i] = y[i] * y[i]
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
    z::Y
end

Job(work, ::AbstractDict) = begin
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    Job(x, similar(x), similar(x))
end

function launch!(job::Job)
    groups = cld(length(job.x), THREADS)
    launch(affine!, THREADS, groups, job.y, job.x)
    launch(square!, THREADS, groups, job.z, job.y)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.z))
