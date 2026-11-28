# KernelBench-style modified Bessel function of the first kind of order 0 of a flat float32 vector, one thread per element, on the
# schedule of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has no device Bessel function.
# The body is the power series I0 = sum (x^2 / 4)^k / (k!)^2, whose terms are all positive, so it has no cancellation: 30 terms reach
# below 1e-12 of the sum for |x| <= 20, and their reciprocals of k^2 are constants unrolled at compile time, as E2_i0's _mojo.mojo has them.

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

@inline function bessel_i0(x::Float32)
    y = 0.25f0 * x * x
    term = 1f0
    s = 1f0
    Base.Cartesian.@nexprs 30 k -> begin
        term *= y * (1f0 / (k * k))
        s += term
    end
    return s
end

function i0_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = bessel_i0(x[i])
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
    launch(i0_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
