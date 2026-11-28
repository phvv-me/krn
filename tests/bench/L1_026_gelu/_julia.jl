# KernelBench level 1, problem 26 in Julia: the exact GELU, x * Phi(x) with erf, one thread per element. On CUDA erf is
# libdevice's erff, called as CUDA.jl's SpecialFunctions extension does (ext/SpecialFunctionsExt.jl). Metal has no device erf
# and Base has none, so on Metal erf is Abramowitz and Stegun 7.1.26 (|error| <= 1.5e-7).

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
    @inline function erf32(x)
        t = 1f0 / (1f0 + 0.3275911f0 * abs(x))
        y = 1f0 - t * (0.254829592f0 + t * (-0.284496736f0 + t * (1.421413741f0 + t * (-1.453152027f0 + t * 1.061405429f0)))) * exp(-x * x)
        return copysign(y, x)
    end
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
    @inline erf32(x::Float32) = ccall("extern __nv_erff", llvmcall, Cfloat, (Cfloat,), x)
end

const THREADS = 256
const INV_SQRT2 = 0.70710678118654752440f0

function gelu!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = @inbounds x[i]
        @inbounds y[i] = 0.5f0 * v * (1f0 + erf32(v * INV_SQRT2))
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
