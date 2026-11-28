# Correctness folder A1 in Julia: the histogram of the low byte of each 16-bit pattern, one atomic add per pattern. Each thread
# adds one to its bin on the device counts with an atomic add, so every 256-thread group collides on every bin (the global
# scatter-add of the Mojo version). The counts are integers, exact in any order, and are written as float32 in three equal
# columns, one per bin type (u32, float16 and bfloat16).

@static if Sys.isapple()
    using Metal
else
    using CUDA
end

@static if Sys.isapple()
    const Dev = MtlArray
    lid() = thread_position_in_threadgroup()
    wid() = threadgroup_position_in_grid()
    @inline bump!(A, i, v) = Metal.@atomic A[i] += v
    launch(kernel, threads, groups, args...) = @metal threads = threads groups = groups kernel(args...)
else
    const Dev = CuArray
    lid() = threadIdx()
    wid() = blockIdx()
    @inline bump!(A, i, v) = CUDA.@atomic A[i] += v
    launch(kernel, threads, groups, args...) = @cuda threads = threads blocks = groups kernel(args...)
end

const THREADS = 256
const BINS = 256
const BIN_TYPES = 3

function add_codes!(counts, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= length(codes)
        bump!(counts, Int(@inbounds(codes[i]) & 0xff) + 1, 0x00000001)
    end
    return nothing
end

struct Job{C,X}
    codes::X
    counts::C
end

Job(work, ::AbstractDict) = begin
    codes = Dev(collect(reinterpret(UInt16, read(joinpath(work, "in", "codes.uint16.bin")))))
    Job(codes, Dev(zeros(UInt32, BINS)))
end

function launch!(job::Job)
    fill!(job.counts, 0x00000000)
    launch(add_codes!, THREADS, cld(length(job.codes), THREADS), job.counts, job.codes)
    return job
end

function write_outputs(job::Job, work)
    counts = Float32.(Array(job.counts))
    write(joinpath(work, "out", "y.bin"), [counts[bin] for _ in 1:BIN_TYPES, bin in 1:BINS])
end
