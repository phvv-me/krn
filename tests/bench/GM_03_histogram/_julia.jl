# GPU MODE problem 3 in Julia: the histogram of 256 byte codes in two kernels. Each threadgroup of 256 threads counts a grid-stride share of
# the codes into threadgroup memory with atomic adds, then adds its 256 local bins into the global counts with one atomic add per bin.
# Integer atomics make the counts exact in any order, and the global counts are zeroed before each launch. The codes arrive as float32
# values in [0, 256) and are truncated to their byte, as the reference does. The counts are converted to float32 when written.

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
    @inline bump!(A, i, v) = Metal.@atomic A[i] += v
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    shared(T, dims) = CuStaticSharedArray(T, dims)
    sync() = sync_threads()
    @inline bump!(A, i, v) = CUDA.@atomic A[i] += v
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256
const BINS = 256
const MAX_GROUPS = 256

function histogram_blocks!(counts, codes, groups)
    tid = lid().x
    local_counts = shared(UInt32, (BINS,))
    @inbounds local_counts[tid] = 0x00000000
    sync()
    for i in (wid().x - 1) * THREADS + tid:groups * THREADS:length(codes)
        bump!(local_counts, Int(trunc(Int32, @inbounds codes[i])) + 1, 0x00000001)
    end
    sync()
    bump!(counts, tid, @inbounds local_counts[tid])
    return nothing
end

struct Job{X,C}
    codes::X
    counts::C
    groups::Int
end

Job(work, ::AbstractDict) = begin
    codes = Dev(collect(reinterpret(Float32, read(joinpath(work, "in", "codes.bin")))))
    groups = min(MAX_GROUPS, cld(length(codes), THREADS))
    Job(codes, Dev(zeros(UInt32, BINS)), groups)
end

function launch!(job::Job)
    fill!(job.counts, 0x00000000)
    launch(histogram_blocks!, THREADS, job.groups, job.counts, job.codes, job.groups)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Float32.(Array(job.counts)))
