# Correctness folder F7 (packed quads) in Julia: each word of four 8-bit lanes, lane 0 and 1 the two bytes of the code and lanes 2 and 3
# their complements, unpacked as a quad of UInt8 lanes and as a quad of Int8 lanes (the same bits read unsigned and signed), then
# repacked into a word from the lanes (the Mojo version's form). The lanes and both repacked words are written as int64, which holds
# every column exactly: the Int8 lanes are negative and a repacked UInt8 word needs 32 bits.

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
const COLUMNS = 10

function unpack_quads!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        code = UInt32(@inbounds codes[i])
        word = code | ((code ⊻ UInt32(0x0000ffff)) << UInt32(16))
        unsigned = reinterpret(NTuple{4,UInt8}, word)
        signed = reinterpret(NTuple{4,Int8}, word)
        @inbounds y[1, i] = Int64(unsigned[1])
        @inbounds y[2, i] = Int64(unsigned[2])
        @inbounds y[3, i] = Int64(unsigned[3])
        @inbounds y[4, i] = Int64(unsigned[4])
        @inbounds y[5, i] = Int64(reinterpret(UInt32, unsigned))
        @inbounds y[6, i] = Int64(signed[1])
        @inbounds y[7, i] = Int64(signed[2])
        @inbounds y[8, i] = Int64(signed[3])
        @inbounds y[9, i] = Int64(signed[4])
        @inbounds y[10, i] = Int64(reinterpret(UInt32, signed))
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
    launch(unpack_quads!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.int64.bin"), Array(job.y))
