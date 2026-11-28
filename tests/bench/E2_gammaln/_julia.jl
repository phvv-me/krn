# KernelBench-style log of the absolute gamma function of a flat float32 vector, one thread per element, on the schedule of the
# Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has no device lgamma. Arguments below
# 12 move up by the recurrence Gamma(x) = x Gamma(x), keeping the sum of the logs passed, and from 12 on the Stirling series
# of Abramowitz and Stegun 6.1.41 gives ln Gamma (its remainder is below 2e-11 there).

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

@inline function stirling(x::Float32)
    r = 1f0 / x
    r2 = r * r
    return (x - 0.5f0) * log(x) - x + 0.9189385332046728f0 + r * (0.08333333333333333f0 - r2 * (0.002777777777777778f0 - r2 * 0.0007936507936507937f0))
end

@inline function lgamma_shifted(x::Float32)
    shift = 0f0
    for _ in 1:12
        if x < 12f0
            shift += log(x)
            x += 1f0
        end
    end
    return stirling(x) - shift
end

function gammaln_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = lgamma_shifted(x[i])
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
    launch(gammaln_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
