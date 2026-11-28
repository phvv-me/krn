# Correctness folder U1 (UTF-8 two-byte rows) in Julia: the first invalid byte, validity and code-point count of each row, from the closed form
# of Unicode's well-formed byte table (Table 3-7), one thread a row (the Mojo version's form). A row is valid when both bytes are ASCII (two
# code points) or a lead byte C2 to DF meets a continuation byte 80 to BF (one). Otherwise its first invalid byte is the second when the first
# is ASCII, else the first. The outputs are uint32, since 4294967295 (no invalid byte) is past float32's exact integers.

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
const COLUMNS = 3
const NONE = UInt32(0xffffffff)

function utf8_rows!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        pattern = UInt32(@inbounds codes[i])
        first = pattern >> UInt32(8)
        second = pattern & UInt32(0xff)
        ascii_first = first < UInt32(0x80)
        valid = (ascii_first && second < UInt32(0x80)) ||
                (first >= UInt32(0xc2) && first <= UInt32(0xdf) && second >= UInt32(0x80) && second <= UInt32(0xbf))
        @inbounds y[1, i] = valid ? NONE : (ascii_first ? UInt32(1) : UInt32(0))
        @inbounds y[2, i] = valid ? UInt32(1) : UInt32(0)
        @inbounds y[3, i] = valid ? (ascii_first ? UInt32(2) : UInt32(1)) : UInt32(0)
    end
    return nothing
end

struct Job{Y,C}
    codes::C
    y::Y
end

Job(work, ::AbstractDict) = begin
    codes = Dev(collect(reinterpret(UInt16, read(joinpath(work, "in", "codes.uint16.bin")))))
    Job(codes, Dev(zeros(UInt32, COLUMNS, length(codes))))
end

function launch!(job::Job)
    launch(utf8_rows!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.uint32.bin"), Array(job.y))
