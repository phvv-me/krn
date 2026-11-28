# KernelBench level 1, problem 31 in Julia: the exponential linear unit with alpha 1, x for x > 0 and expm1(x) otherwise, one
# thread per element of the flat float32 input, on the schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py,
# revision v3.9.0). The negative branch uses expm1, which Metal provides for Float32, so it keeps its relative accuracy near zero.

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

function elu_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = @inbounds x[i]
        @inbounds y[i] = v > 0f0 ? v : expm1(v)
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    n = parse(Int, constants["batch"]) * parse(Int, constants["dim"])
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    Job(x, similar(x, n))
end

function launch!(job::Job)
    launch(elu_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
