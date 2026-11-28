# KernelBench-style elementwise error function of a flat float32 vector, one thread per element, on the schedule of the
# Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). On CUDA erf is libdevice's erff. Metal has
# no device erf, so there it is Abramowitz and Stegun 7.1.26 (|error| <= 1.5e-7), as in the gelu template.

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

function erf_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = erf32(x[i])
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
    launch(erf_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
