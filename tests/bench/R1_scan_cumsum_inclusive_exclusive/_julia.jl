# Correctness folder R1 in Julia: inclusive and exclusive prefix sums of an int32 vector that wraps, one threadgroup of 256 threads walking
# it in 1024-value chunks of four coalesced 256-value slices, with CUB's BlockScanWarpScans warp scans and per-chunk barrier
# (cub/block/specializations/block_scan_warp_scans.cuh). Int32 addition wraps as the reference's int32 scan does. Each element's pair is
# one row of the reference's (length, 2) array, held as Julia's (2, length). Codes arrive as float32 values k, the int32 words of k times 2654435761.

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    shared(T, dims) = MtlThreadGroupArray(T, dims)
    sync() = threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    shfl_up(v, d) = simd_shuffle_up(v, d)
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    shared(T, dims) = CuStaticSharedArray(T, dims)
    sync() = sync_threads()
    shfl_up(v, d) = shfl_up_sync(0xffffffff, v, d)
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256
const WARPS = THREADS ÷ 32
const PER_THREAD = 4
const CHUNK = THREADS * PER_THREAD
const MULTIPLIER = 0x9E3779B1

@inline load(x, i, n) = i <= n ? @inbounds(x[i]) : Int32(0)

@inline function warp_scan(v, lane)
    for d in (1, 2, 4, 8, 16)
        up = shfl_up(v, d)
        if lane > d
            v += up
        end
    end
    return v
end

function scan_rows!(y, x)
    tid = lid().x
    n = length(x)
    lane, warp = (tid - 1) % 32 + 1, (tid - 1) ÷ 32 + 1
    totals = shared(Int32, (WARPS, PER_THREAD, 2))
    carry = Int32(0)
    slot = 1
    for c0 in 0:CHUNK:n - 1
        values = ntuple(j -> load(x, c0 + (j - 1) * THREADS + tid, n), Val(PER_THREAD))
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
                    prefix += total
                end
                carry += total
            end
            i = c0 + (j - 1) * THREADS + tid
            if i <= n
                inclusive = prefix + scans[j]
                @inbounds y[1, i] = inclusive
                @inbounds y[2, i] = inclusive - load(x, i, n)
            end
        end
        slot = 3 - slot
    end
    return nothing
end

struct Job{X,Y}
    x::X
    y::Y
end

Job(work, constants::AbstractDict) = begin
    n = parse(Int, constants["length"])
    codes = collect(reinterpret(Float32, read(joinpath(work, "in", "codes.bin"))))
    words = reinterpret(Int32, UInt32.(trunc.(UInt32, codes)) .* MULTIPLIER)
    x = Dev(collect(words))
    Job(x, similar(x, Int32, 2, n))
end

function launch!(job::Job)
    launch(scan_rows!, THREADS, 1, job.y, job.x)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.int32.bin"), Array(job.y))
