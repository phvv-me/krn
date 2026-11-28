# Correctness folder F7 (packed pairs) in Julia: each word of two 16-bit lanes, lane 0 the code and lane 1 its partner under the odd
# multiplier 40503, unpacked as a pair of UInt16 lanes and as a pair of Int16 lanes (the same bits read unsigned and signed), then
# repacked into a word from the lanes (the Mojo version's form). The lanes and repacked words are written as int64, which holds every
# column exactly: the signed lanes are negative and a repacked word needs 32 bits.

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
const COLUMNS = 6
const MULTIPLIER = UInt32(40503)

function unpack_pairs!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        code = UInt32(@inbounds codes[i])
        partner = (code * MULTIPLIER) & UInt32(0xffff)
        word = code | (partner << UInt32(16))
        unsigned = reinterpret(NTuple{2,UInt16}, word)
        signed = reinterpret(NTuple{2,Int16}, word)
        @inbounds y[1, i] = Int64(unsigned[1])
        @inbounds y[2, i] = Int64(unsigned[2])
        @inbounds y[3, i] = Int64(reinterpret(UInt32, unsigned))
        @inbounds y[4, i] = Int64(signed[1])
        @inbounds y[5, i] = Int64(signed[2])
        @inbounds y[6, i] = Int64(reinterpret(UInt32, signed))
    end
    return nothing
end

struct Job{Y,C}
    codes::C
    y::Y
end

Job(work, ::AbstractDict) = begin
    codes = Dev(collect(reinterpret(UInt16, read(joinpath(work, "in", "codes.uint16.bin")))))
    Job(codes, Dev(zeros(Int64, COLUMNS, length(codes))))
end

function launch!(job::Job)
    launch(unpack_pairs!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.int64.bin"), Array(job.y))
