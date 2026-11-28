# KernelBench level 1, problem 46 in Julia: 3D average pooling with a cubic window of 3, stride 2 and padding 1, one threadgroup per
# output line along the fastest axis, each thread summing the window of its outputs and dividing by 27, as torch counts the zero
# padding. The input is staged padded with zeros as (width, height, depth, batch * channels), so a window never checks its bounds.
# NumPy's C-order (batch, channel, depth, height, width) is Julia's (width, height, depth, channel, batch).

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

# A line of 128 outputs fills one threadgroup of 128 threads, the lanes that have an output.
const THREADS = 128
const WINDOW, STRIDE, PADDING = (3, 3, 3), (2, 2, 2), (1, 1, 1)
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
        for a in 0:WINDOW[1]-1, b in 0:WINDOW[2]-1, c in 0:WINDOW[3]-1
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
    d1, d2, d3 = parse(Int, constants["depth"]), parse(Int, constants["height"]), parse(Int, constants["width"])
    shape = (d3, d2, d1, parse(Int, constants["channels"]) * parse(Int, constants["batch"]))
    host = reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), shape)
    padded = zeros(Float32, shape .+ (2PADDING[1], 2PADDING[2], 2PADDING[3], 0))
    padded[PADDING[1]+1:PADDING[1]+shape[1], PADDING[2]+1:PADDING[2]+shape[2], PADDING[3]+1:PADDING[3]+shape[3], :] = host
    out = pooled.(shape[1:3], WINDOW, STRIDE, PADDING)
    Job(Dev(padded), Dev(fill(0f0, out..., shape[4])))
end

function launch!(job::Job)
    launch(avg_pool!, THREADS, length(job.y) ÷ size(job.y, 1), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
