# KernelBench level 1, problem 26 in Julia: the exact GELU, x * Phi(x) with erf, one thread per element. Base has no erf and
# Metal has no device erf, so erf is Abramowitz and Stegun 7.1.26 (|error| <= 1.5e-7), the same code on both backends.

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
const INV_SQRT2 = 0.70710678118654752440f0

@inline function erf_as(x)
    t = 1f0 / (1f0 + 0.3275911f0 * abs(x))
    y = 1f0 - t * (0.254829592f0 + t * (-0.284496736f0 + t * (1.421413741f0 + t * (-1.453152027f0 + t * 1.061405429f0)))) * exp(-x * x)
    return copysign(y, x)
end

function gelu!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = x[i]
        y[i] = 0.5f0 * v * (1f0 + erf_as(v * INV_SQRT2))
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
    launch(gelu!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
