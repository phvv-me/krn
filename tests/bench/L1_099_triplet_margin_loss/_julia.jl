# KernelBench level 1, problem 99 in Julia: the triplet margin loss with margin one, in two kernels with no atomics. One threadgroup of 256
# threads per row sums the squared differences of the anchor from the positive and from the negative, each with torch's epsilon of 1e-6.
# Reductions are SIMD-group shuffle trees (NVIDIA's "Faster Parallel Reductions on Kepler"). The row loss is max(0, d(a, p) - d(a, n) + 1)
# with d the Euclidean norm. The second kernel divides the sum of the row losses by the row count once. NumPy's C-order (batch, dim) is Julia's (dim, batch).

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
    shfl_down(v, d) = simd_shuffle_down(v, d)
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    shared(T, dims) = CuStaticSharedArray(T, dims)
    sync() = sync_threads()
    shfl_down(v, d) = shfl_down_sync(0xffffffff, v, d)
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256
const WARPS = THREADS ÷ 32
const MARGIN, EPS = 1f0, 1f-6

# The reduction of v over the threadgroup with op, the same on every thread.
function block_reduce(op, part, tid, v)
    for d in (16, 8, 4, 2, 1)
        v = op(v, shfl_down(v, d))
    end
    sync()
    if (tid - 1) % 32 == 0
        part[(tid - 1) ÷ 32 + 1] = v
    end
    sync()
    total = @inbounds part[1]
    for k in 2:WARPS
        total = op(total, @inbounds part[k])
    end
    return total
end

function row_losses!(losses, a, p, n)
    tid, b = lid().x, wid().x
    dim = size(a, 1)
    part = shared(Float32, (WARPS,))
    sp, sn = 0f0, 0f0
    for j in tid:THREADS:dim
        x = @inbounds a[j, b]
        u = x - @inbounds(p[j, b]) + EPS
        v = x - @inbounds(n[j, b]) + EPS
        sp += u * u
        sn += v * v
    end
    dp = sqrt(block_reduce(+, part, tid, sp))
    dn = sqrt(block_reduce(+, part, tid, sn))
    if tid == 1
        @inbounds losses[b] = max(0f0, dp - dn + MARGIN)
    end
    return nothing
end

function mean_rows!(y, losses, count)
    tid = lid().x
    part = shared(Float32, (WARPS,))
    s = 0f0
    for i in tid:THREADS:length(losses)
        s += @inbounds losses[i]
    end
    total = block_reduce(+, part, tid, s)
    if tid == 1
        y[1] = total / count
    end
    return nothing
end

struct Job{X,L,Y}
    anchor::X
    positive::X
    negative::X
    losses::L
    y::Y
end

Job(work, constants::AbstractDict) = begin
    batch, dim = parse(Int, constants["batch"]), parse(Int, constants["dim"])
    input(name) = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", name * ".bin")))), dim, batch))
    anchor = input("anchor")
    Job(anchor, input("positive"), input("negative"), similar(anchor, batch), similar(anchor, 1))
end

function launch!(job::Job)
    launch(row_losses!, THREADS, length(job.losses), job.losses, job.anchor, job.positive, job.negative)
    launch(mean_rows!, THREADS, 1, job.y, job.losses, Float32(length(job.losses)))
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
