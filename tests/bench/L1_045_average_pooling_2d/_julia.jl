# KernelBench level 1, problem 45 in Julia: 2D average pooling with the square window tiling the input, one threadgroup of 256 threads per
# output line, each thread summing the 11 by 11 window of its outputs and dividing by the window's size. The input is staged as
# (width, height, 1, batch * channels), so one kernel serves every rank and the unused axis has a window of one. NumPy's C-order
# (batch, channel, height, width) is Julia's (width, height, channel, batch), so the input is viewed as (width, height, 1, channel * batch).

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
const WINDOW, STRIDE, PADDING = (11, 11, 1), (11, 11, 1), (0, 0, 0)
const COUNT = Float32(prod(WINDOW))

pooled(n, k, s, p) = (n + 2p - k) ÷ s + 1

function avg_pool!(y, x)
    tid = lid().x
    n1, n2, n3, _ = size(y)
    g = wid().x - 1
    o2 = g % n2 + 1
    o3 = (g ÷ n2) % n3 + 1
    pl = g ÷ (n2 * n3) + 1
    r2, r3 = (o2 - 1) * STRIDE[2] + 1, (o3 - 1) * STRIDE[3] + 1
    for o1 in tid:THREADS:n1
        r1 = (o1 - 1) * STRIDE[1] + 1
        s = 0f0
        for c in 0:WINDOW[3]-1, b in 0:WINDOW[2]-1, a in 0:WINDOW[1]-1
            s += @inbounds x[r1 + a, r2 + b, r3 + c, pl]
        end
        @inbounds y[o1, o2, o3, pl] = s / COUNT
    end
    return nothing
end

struct Job{X}
    x::X
    y::X
end

Job(work, constants::AbstractDict) = begin
    shape = (parse(Int, constants["width"]), parse(Int, constants["height"]), 1, parse(Int, constants["channels"]) * parse(Int, constants["batch"]))
    host = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), shape)
    out = pooled.(shape[1:3], WINDOW, STRIDE, PADDING)
    Job(Dev(host), Dev(fill(0f0, out..., shape[4])))
end

function launch!(job::Job)
    launch(avg_pool!, THREADS, length(job.y) ÷ size(job.y, 1), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
