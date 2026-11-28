# KernelBench level 1, problem 42 in Julia: 2D max pooling, one threadgroup of 256 threads per output line, each thread folding the
# dilated 4 by 4 windows of its outputs along the line. One kernel serves every rank: the input is staged padded with -Inf as
# (width, height, 1, batch * channels), so a window never checks its bounds, and the unused axis has a window of one. NumPy's C-order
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
const WINDOW, STRIDE, PADDING, DILATION = (4, 4, 1), (1, 1, 1), (1, 1, 0), (1, 1, 1)

pooled(n, k, s, p, d) = (n + 2p - d * (k - 1) - 1) ÷ s + 1

function max_pool!(y, x)
    tid = lid().x
    n1, n2, n3, _ = size(y)
    g = wid().x - 1
    o2 = g % n2 + 1
    o3 = (g ÷ n2) % n3 + 1
    pl = g ÷ (n2 * n3) + 1
    r2, r3 = (o2 - 1) * STRIDE[2] + 1, (o3 - 1) * STRIDE[3] + 1
    for o1 in tid:THREADS:n1
        r1 = (o1 - 1) * STRIDE[1] + 1
        m = -Inf32
        for a in 0:WINDOW[1]-1, b in 0:WINDOW[2]-1, c in 0:WINDOW[3]-1
            m = max(m, @inbounds x[r1 + a * DILATION[1], r2 + b * DILATION[2], r3 + c * DILATION[3], pl])
        end
        @inbounds y[o1, o2, o3, pl] = m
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
    padded = fill(-Inf32, shape .+ (2PADDING[1], 2PADDING[2], 2PADDING[3], 0))
    padded[PADDING[1]+1:PADDING[1]+shape[1], PADDING[2]+1:PADDING[2]+shape[2], PADDING[3]+1:PADDING[3]+shape[3], :] = host
    out = pooled.(shape[1:3], WINDOW, STRIDE, PADDING, DILATION)
    Job(Dev(padded), Dev(fill(0f0, out..., shape[4])))
end

function launch!(job::Job)
    launch(max_pool!, THREADS, length(job.y) ÷ size(job.y, 1), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
