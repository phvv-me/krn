# KernelBench-style exponentially scaled modified Bessel function of order 0 of a flat float32 vector, one thread per element, on the
# schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has no device Bessel function.
# For |x| < 20 the body is exp(-|x|) times the power series of i0, whose positive terms have no cancellation. From 20 on it is the
# asymptotic series of Abramowitz and Stegun 9.7.1, whose 12 terms keep large arguments at their relative accuracy, unrolled with constant reciprocals.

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
const TAU = Float32(2π)

@inline function i0_series(x::Float32)
    y = 0.25f0 * x * x
    term = 1f0
    s = 1f0
    Base.Cartesian.@nexprs 30 k -> begin
        term *= y * (1f0 / (k * k))
        s += term
    end
    return s
end

@inline function i0e_asymptotic(ax::Float32)
    r = 1f0 / (8f0 * ax)
    term = 1f0
    s = 1f0
    Base.Cartesian.@nexprs 12 k -> begin
        term *= Float32((2k - 1) * (2k - 1)) * r / Float32(k)
        s += term
    end
    return s / sqrt(TAU * ax)
end

@inline function bessel_i0e(x::Float32)
    ax = abs(x)
    return ax < 20f0 ? i0_series(ax) * exp(-ax) : i0e_asymptotic(ax)
end

function i0e_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = bessel_i0e(x[i])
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
    launch(i0e_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
