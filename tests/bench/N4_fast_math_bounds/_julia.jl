# Correctness folder N4 (fast math bounds) in Julia: the reciprocal square root of each float32 value in [0.5, 1000] by the approximate
# form the target provides, one thread an element. Metal's fast_rsqrt is the air approximation (the Mojo version's form), and CUDA's is
# rsqrt.approx, which @fastmath 1 / sqrt lowers to. The result stays within the folder's bound of 4 float32 units of the last place.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    approx_rsqrt(x) = Metal.rsqrt_fast(x)
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    approx_rsqrt(x) = @fastmath 1f0 / sqrt(x)
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256

function fast_rsqrt!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(x)
        @inbounds y[i] = approx_rsqrt(x[i])
    end
    return nothing
end

struct Job{X}
    x::X
    y::X
end

Job(work, ::AbstractDict) = begin
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    Job(x, similar(x))
end

function launch!(job::Job)
    launch(fast_rsqrt!, THREADS, cld(length(job.x), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
