# GPU MODE problem 2 in Julia: the inclusive prefix sum of one vector, in three kernels. Each threadgroup scans a block of 1024 values
# (four coalesced slices of 256, a SIMD-group shuffle scan within each warp and one barrier for the warp totals, as CUB's
# BlockScanWarpScans in cub/block/specializations/block_scan_warp_scans.cuh) and keeps the block total. One threadgroup then turns the
# block totals into exclusive offsets, and each block adds its offset. No atomics, so the order is fixed.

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
    shfl_up(v, d) = simd_shuffle_up(v, d)
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    shared(T, dims) = CuStaticSharedArray(T, dims)
    sync() = sync_threads()
    shfl_up(v, d) = shfl_up_sync(0xffffffff, v, d)
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256
const WARPS = THREADS ÷ 32
const PER_THREAD = 4
const CHUNK = THREADS * PER_THREAD

@inline load(x, i, n) = i <= n ? @inbounds(x[i]) : 0f0

@inline function warp_scan(v, lane)
    for d in (1, 2, 4, 8, 16)
        up = shfl_up(v, d)
        if lane > d
            v += up
        end
    end
    return v
end

function scan_blocks!(y, totals, x)
    b, tid = wid().x, lid().x
    n = length(x)
    lane, warp = (tid - 1) % 32 + 1, (tid - 1) ÷ 32 + 1
    part = shared(Float32, (WARPS, PER_THREAD))
    c0 = (b - 1) * CHUNK
    values = ntuple(j -> load(x, c0 + (j - 1) * THREADS + tid, n), Val(PER_THREAD))
    scans = map(v -> warp_scan(v, lane), values)
    if lane == 32
        for j in 1:PER_THREAD
            @inbounds part[warp, j] = scans[j]
        end
    end
    sync()
    carry = 0f0
    for j in 1:PER_THREAD
        prefix = carry
        for k in 1:WARPS
            total = @inbounds part[k, j]
            if k < warp
                prefix += total
            end
            carry += total
        end
        i = c0 + (j - 1) * THREADS + tid
        if i <= n
            @inbounds y[i] = prefix + scans[j]
        end
    end
    if tid == 1
        @inbounds totals[b] = carry
    end
    return nothing
end

# The exclusive sum over the threads of one threadgroup of v, from the warp scans and the warp totals in part.
function thread_offset(part, tid, v)
    lane, warp = (tid - 1) % 32 + 1, (tid - 1) ÷ 32 + 1
    inclusive = warp_scan(v, lane)
    if lane == 32
        @inbounds part[warp] = inclusive
    end
    sync()
    prefix = 0f0
    for k in 1:warp-1
        prefix += @inbounds part[k]
    end
    return inclusive - v + prefix
end

# Turns the block totals into exclusive offsets: each thread takes a contiguous segment of them, and the segments' totals are
# offset across the threads.
function offsets!(totals)
    tid = lid().x
    nb = length(totals)
    seg = cld(nb, THREADS)
    lo, hi = (tid - 1) * seg + 1, min(tid * seg, nb)
    part = shared(Float32, (WARPS,))
    total = 0f0
    for g in lo:hi
        total += @inbounds totals[g]
    end
    running = thread_offset(part, tid, total)
    for g in lo:hi
        t = @inbounds totals[g]
        @inbounds totals[g] = running
        running += t
    end
    return nothing
end

function add_offsets!(y, totals)
    b, tid = wid().x, lid().x
    n = length(y)
    for j in 0:PER_THREAD-1
        i = (b - 1) * CHUNK + j * THREADS + tid
        if i <= n
            @inbounds y[i] += totals[b]
        end
    end
    return nothing
end

struct Job{X,T}
    x::X
    y::X
    totals::T
end

Job(work, ::AbstractDict) = begin
    x = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))))
    Job(x, similar(x), similar(x, cld(length(x), CHUNK)))
end

function launch!(job::Job)
    blocks = length(job.totals)
    launch(scan_blocks!, THREADS, blocks, job.y, job.totals, job.x)
    launch(offsets!, THREADS, 1, job.totals)
    launch(add_offsets!, THREADS, blocks, job.y, job.totals)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
