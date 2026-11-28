# GPU MODE problem 5 in Julia: the sum of one vector, in two kernels with no atomics, so the order is fixed. Each threadgroup of 256
# threads sums a block of 1024 values in four coalesced slices and a SIMD-group shuffle tree with one partial per SIMD group in
# threadgroup memory gives the block total (NVIDIA's "Faster Parallel Reductions on Kepler"). One threadgroup then sums the block
# totals the same way into the single output.

share("backend", "device_shuffle_down")

const THREADS = 256
const WARPS = THREADS ÷ 32
const PER_THREAD = 4
const CHUNK = THREADS * PER_THREAD

share("block_total")

function block_sums!(partials, x)
    b, tid = wid().x, lid().x
    n = length(x)
    part = shared(Float32, (WARPS,))
    s = 0f0
    for j in 0:PER_THREAD-1
        i = (b - 1) * CHUNK + j * THREADS + tid
        if i <= n
            s += @inbounds x[i]
        end
    end
    total = block_total(part, tid, s)
    if tid == 1
        partials[b] = total
    end
    return nothing
end

function total_sum!(y, partials)
    tid = lid().x
    part = shared(Float32, (WARPS,))
    s = 0f0
    for i in tid:THREADS:length(partials)
        s += @inbounds partials[i]
    end
    total = block_total(part, tid, s)
    if tid == 1
        y[1] = total
    end
    return nothing
end

struct Job{X}
    x::X
    y::X
    partials::X
end

Job(work, ::AbstractDict) = begin
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    Job(x, similar(x, 1), similar(x, cld(length(x), CHUNK)))
end

function launch!(job::Job)
    launch(block_sums!, THREADS, length(job.partials), job.partials, job.x)
    launch(total_sum!, THREADS, 1, job.y, job.partials)
    return job
end

share("write_y")