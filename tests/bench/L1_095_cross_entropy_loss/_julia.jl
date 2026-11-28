# KernelBench level 1, problem 95 in Julia: the cross entropy of each row, then its mean, in two kernels with no atomics. One threadgroup
# of 256 threads per row finds the row's maximum, sums the exponentials of the shifted logits and writes logsumexp minus the target's
# logit. Reductions are SIMD-group shuffle trees (NVIDIA's "Faster Parallel Reductions on Kepler"). The second kernel divides the sum of
# the row losses by the row count once. NumPy's C-order (batch, classes) is Julia's (classes, batch), so a row is a column.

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

function row_losses!(losses, logits, targets)
    tid, b = lid().x, wid().x
    classes = size(logits, 1)
    part = shared(Float32, (WARPS,))
    m = -Inf32
    for j in tid:THREADS:classes
        m = max(m, @inbounds logits[j, b])
    end
    m = block_reduce(max, part, tid, m)
    s = 0f0
    for j in tid:THREADS:classes
        s += exp(@inbounds(logits[j, b]) - m)
    end
    s = block_reduce(+, part, tid, s)
    if tid == 1
        label = min(floor(Int, @inbounds(targets[b]) * classes), classes - 1) + 1
        @inbounds losses[b] = log(s) + m - logits[label, b]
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
    logits::X
    targets::L
    losses::L
    y::Y
end

Job(work, constants::AbstractDict) = begin
    batch, classes = parse(Int, constants["batch"]), parse(Int, constants["classes"])
    logits = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "logits.bin")))), classes, batch))
    targets = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "targets.bin")))))
    Job(logits, targets, similar(targets), similar(targets, 1))
end

function launch!(job::Job)
    launch(row_losses!, THREADS, length(job.losses), job.losses, job.logits, job.targets)
    launch(mean_rows!, THREADS, 1, job.y, job.losses, Float32(length(job.losses)))
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
