# Correctness folder F7 (packed float words) in Julia: each 32-bit word of two 16-bit lanes, lane 0 the code and lane 1 its partner,
# copied through a packed pair of float16 lanes and a packed pair of 16-bit bfloat16 lanes (the Mojo version's form, with the bf16
# lanes held as UInt16 since the BFloat16 type is not a direct dependency of the drivers). A copy moves the bits, so every word returns
# unchanged, NaN payloads included. The words are written as uint32, which float32 cannot hold exactly.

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
const COPIES = 2
const MULTIPLIER = UInt32(40503)

function copy_words!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        code = UInt32(@inbounds codes[i])
        partner = (code * MULTIPLIER) & UInt32(0xffff)
        word = code | (partner << UInt32(16))
        @inbounds y[1, i] = reinterpret(UInt32, reinterpret(NTuple{2,Float16}, word))
        @inbounds y[2, i] = reinterpret(UInt32, reinterpret(NTuple{2,UInt16}, word))
    end
    return nothing
end

struct Job{Y,C}
    codes::C
    y::Y
end

Job(work, ::AbstractDict) = begin
    codes = Dev(collect(reinterpret(UInt16, read(joinpath(work, "in", "codes.uint16.bin")))))
    Job(codes, Dev(zeros(UInt32, COPIES, length(codes))))
end

function launch!(job::Job)
    launch(copy_words!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.uint32.bin"), Array(job.y))
