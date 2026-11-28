# KernelBench level 1, problem 36 in Julia: RMS norm over the channel axis, one thread per (pixel, sample) that walks the channels
# of its pixel, first for the sum of squares and then for the scaled values. Adjacent threads hold adjacent pixels, so every
# channel's load coalesces across the threadgroup. NumPy's C-order (batch, channel, dim1, dim2) is Julia's (dim1 * dim2, channel,
# batch), so a pixel's channels sit one plane apart.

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
const EPS = 1f-5

function rms_pixels!(y, x)
    i = (wid().x - 1) * THREADS + lid().x
    plane, channels, batch = size(x)
    if i <= plane * batch
        p, b = (i - 1) % plane + 1, (i - 1) ÷ plane + 1
        s = 0f0
        for c in 1:channels
            v = @inbounds x[p, c, b]
            s += v * v
        end
        scale = 1f0 / sqrt(s / channels + EPS)
        for c in 1:channels
            @inbounds y[p, c, b] = x[p, c, b] * scale
        end
    end
    return nothing
end

struct Job{X}
    x::X
    y::X
end

Job(work, constants::AbstractDict) = begin
    batch, features = parse(Int, constants["batch"]), parse(Int, constants["features"])
    plane = parse(Int, constants["dim1"]) * parse(Int, constants["dim2"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), plane, features, batch))
    Job(x, similar(x))
end

function launch!(job::Job)
    launch(rms_pixels!, THREADS, cld(length(job.x) ÷ size(job.x, 2), THREADS), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
