# KernelBench-style digamma function of a flat float32 vector, one thread per element, on the schedule of the Triton
# vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Metal has no device digamma. Arguments below 6 move
# up by psi(x) = psi(x + 1) - 1/x (Abramowitz and Stegun 6.3.5), and from 6 on the asymptotic series of A&S 6.3.18 through
# x^-10 is within 1e-11, the same split as the Triton version in this folder.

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

@inline function digamma_shifted(x::Float32)
    shift = 0f0
    for _ in 1:6
        if x < 6f0
            shift += 1f0 / x
            x += 1f0
        end
    end
    r = 1f0 / (x * x)
    series = r * (0.08333333333333333f0 - r * (0.008333333333333333f0 - r * (0.003968253968253968f0 - r * (0.004166666666666667f0 - r * 0.007575757575757576f0))))
    return log(x) - 0.5f0 / x - series - shift
end

function digamma_elementwise!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = digamma_shifted(x[i])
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
    launch(digamma_elementwise!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
