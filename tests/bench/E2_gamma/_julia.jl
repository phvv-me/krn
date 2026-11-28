# KernelBench-style gamma function of a flat float32 vector, one thread per element, on the schedule of the Triton vector-add
# tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has no device tgamma, so the body is the Lanczos
# approximation with g = 7 and nine coefficients (Godfrey's set, as on Wikipedia's Lanczos page), in float32.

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

# Gamma(x) for x >= 1/2: Gamma(z + 1) = sqrt(2 pi) t^(z + 1/2) e^-t A(z) with t = z + 7.5 and z = x - 1.
@inline function gamma_lanczos(x::Float32)
    z = x - 1f0
    a = 0.99999999999980993f0 + 676.5203681218851f0 / (z + 1f0) - 1259.1392167224028f0 / (z + 2f0) +
        771.32342877765313f0 / (z + 3f0) - 176.61502916214059f0 / (z + 4f0) + 12.507343278686905f0 / (z + 5f0) -
        0.13857109526572012f0 / (z + 6f0) + 9.9843695780195716f-6 / (z + 7f0) + 1.5056327351493116f-7 / (z + 8f0)
    t = z + 7.5f0
    return 2.5066282746310002f0 * t^(z + 0.5f0) * exp(-t) * a
end

function gamma_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = gamma_lanczos(x[i])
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
    launch(gamma_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
