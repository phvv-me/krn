# KernelBench-style Bessel function of the first kind of order 0 of a flat float32 vector, one thread per element, on the schedule of the
# Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has no device Bessel function. For |x| < 8 the
# body is the periodic trapezoidal rule of J0(x) = (1/2pi) integral cos(x sin t) dt on 24 points, grouped by magnitude as E2_j0's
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

# The Hankel asymptotic series of order nu at x >= 8, with mu = 4 nu^2 and phase = (nu / 2 + 1 / 4) pi.
@inline function hankel(x::Float32, mu::Float32, phase::Float32)
    t, p, q, sgn = 1f0, 0f0, 0f0, 1f0
    for k in 0:15
        if iseven(k)
            p += sgn * t
        else
            q += sgn * t
            sgn = -sgn
        end
        t *= (mu - Float32((2k + 1) * (2k + 1))) / (8f0 * Float32(k + 1) * x)
    end
    chi = x - phase
    return sqrt(2f0 / (PI32 * x)) * (p * cos(chi) - q * sin(chi))
end

@inline function bessel_j0(x::Float32)
    ax = abs(x)
    if ax >= 8f0
        return hankel(ax, 0f0, 0.25f0 * PI32)
    end
    total = 2f0 + 2f0 * cos(ax) + 4f0 * (cos(ax * S1) + cos(ax * S2) + cos(ax * S3) + cos(ax * S4) + cos(ax * S5))
    return total / 24f0
end

function j0_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = bessel_j0(x[i])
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
    launch(j0_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
