# KernelBench level 1, problem 90 in Julia: the prefix product of each row, one threadgroup of 256 threads per row walking the row in
# 1024-value chunks of four coalesced 256-value slices. A SIMD-group shuffle scan multiplies each slice across each warp, and one barrier
# per chunk publishes the warp products, which every thread multiplies below its slice and warp with the row's carry. The products
# alternate between two threadgroup slots (CUB's BlockScanWarpScans). NumPy's C-order (batch, length) is Julia's (length, batch).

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

@inline load(x, i, b, n) = i <= n ? @inbounds(x[i, b]) : 1f0

@inline function warp_scan(v, lane)
    for d in (1, 2, 4, 8, 16)
        up = shfl_up(v, d)
        if lane > d
            v *= up
        end
    end
    return v
end

function cumprod_rows!(y, x)
    b, tid = wid().x, lid().x
    n = size(x, 1)
    lane, warp = (tid - 1) % 32 + 1, (tid - 1) ÷ 32 + 1
    totals = shared(Float32, (WARPS, PER_THREAD, 2))
    carry = 1f0
    slot = 1
    for c0 in 0:CHUNK:n - 1
        values = ntuple(j -> load(x, c0 + (j - 1) * THREADS + tid, b, n), Val(PER_THREAD))
        scans = map(v -> warp_scan(v, lane), values)
        if lane == 32
            for j in 1:PER_THREAD
                @inbounds totals[warp, j, slot] = scans[j]
            end
        end
        sync()
        for j in 1:PER_THREAD
            prefix = carry
            for k in 1:WARPS
                total = @inbounds totals[k, j, slot]
                if k < warp
                    prefix *= total
                end
                carry *= total
            end
            i = c0 + (j - 1) * THREADS + tid
            if i <= n
                @inbounds y[i, b] = prefix * scans[j]
            end
        end
        slot = 3 - slot
    end
    return nothing
end

struct Job{X}
    x::X
    y::X
end

Job(work, constants::AbstractDict) = begin
    batch, len = parse(Int, constants["batch"]), parse(Int, constants["length"])
    x = Dev(reshape(collect(reinterpret(Float32, read(joinpath(work, "in", "x.bin")))), len, batch))
    Job(x, similar(x))
end

function launch!(job::Job)
    launch(cumprod_rows!, THREADS, size(job.x, 2), job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
