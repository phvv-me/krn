# KernelBench level 1, problem 88 in Julia: MinGPT's NewGELU, 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), one thread per
# element. tanh is the Metal device intrinsic (and CUDA's on the cards), with no fastmath.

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
const SQRT_2_OVER_PI = 0.79788456080286535588f0

function new_gelu!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        v = x[i]
        y[i] = 0.5f0 * v * (1f0 + tanh(SQRT_2_OVER_PI * (v + 0.044715f0 * v * v * v)))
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
    launch(new_gelu!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
