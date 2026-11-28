# KernelBench-style elementwise exp(x) - 1 of a flat float32 vector, one thread per element, on the schedule of the Triton
# vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has a device expm1 for Float32, the
# Norbert Juffa form, and CUDA's libdevice does too, so the body is the library's own function.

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

function expm1_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = expm1(x[i])
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    n = parse(Int, constants["n"])
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    Job(x, similar(x, n))
end

function launch!(job::Job)
    launch(expm1_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
