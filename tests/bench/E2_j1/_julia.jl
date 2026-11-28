# KernelBench-style Bessel function of the first kind of order 1 of a flat float32 vector, one thread per element, on the schedule of the
# Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has no device Bessel function. For |x| < 8 the
# body is the periodic trapezoidal rule of J1(x) = (1/2pi) integral sin t sin(x sin t) dt on 24 points, grouped by magnitude as E2_j1's
# _mojo.mojo does, with aliasing below 1e-8. From 8 on it is Hankel's asymptotic series (Abramowitz and Stegun 9.2.5) of 16 terms.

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
const PI32 = Float32(π)
const S1, S2, S3 = 0.25881904510252074f0, 0.5f0, 0.70710678118654752f0
const S4, S5 = 0.86602540378443865f0, 0.96592582628906829f0

# The Hankel asymptotic series of order nu at x >= 8, with mu = 4 nu^2 and phase = (nu / 2 + 1 / 4) pi. The sixteen terms are unrolled,
# so their signs, their reciprocals of k + 1 and the parity split between p and q are constants.
@inline function hankel(x::Float32, mu::Float32, phase::Float32)
    r = 1f0 / (8f0 * x)
    t = 1f0
    p = 0f0
    q = 0f0
    Base.Cartesian.@nexprs 16 k -> begin
        j = k - 1
        sg = Float32((-1)^(j ÷ 2))
        if iseven(j)
            p += sg * t
        else
            q += sg * t
        end
        t *= (mu - Float32((2j + 1) * (2j + 1))) * r / Float32(j + 1)
    end
    chi = x - phase
    return sqrt(2f0 / (PI32 * x)) * (p * cos(chi) - q * sin(chi))
end

@inline function j1_magnitude(ax::Float32)
    if ax >= 8f0
        return hankel(ax, 4f0, 0.75f0 * PI32)
    end
    total = 4f0 * (S1 * sin(ax * S1) + S2 * sin(ax * S2) + S3 * sin(ax * S3) + S4 * sin(ax * S4) + S5 * sin(ax * S5))
    return (total + 2f0 * sin(ax)) / 24f0
end

@inline bessel_j1(x::Float32) = x >= 0f0 ? j1_magnitude(x) : -j1_magnitude(-x)

function j1_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = bessel_j1(x[i])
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
    launch(j1_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
