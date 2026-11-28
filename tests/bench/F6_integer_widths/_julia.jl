# Correctness folder F6 in Julia: the low 8, 4 and 2 bits of each byte read as signed and unsigned integers, by the plain idiom of masks
# and two's complement (the value minus 2^b when the top bit of the field is set), as the Mojo version does. Julia has no sub-byte
# element type here, so the four sub-byte columns are integer arithmetic on the byte. The six columns are written as float32, which
# holds every value.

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

@inline signed_field(value::Int32, bits::Int32) = value >= (Int32(1) << (bits - Int32(1))) ? value - (Int32(1) << bits) : value

function widths!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        byte = Int32(@inbounds codes[i])
        low4 = byte & Int32(0xf)
        low2 = byte & Int32(0x3)
        @inbounds y[1, i] = Float32(signed_field(byte, Int32(8)))
        @inbounds y[2, i] = Float32(byte)
        @inbounds y[3, i] = Float32(signed_field(low4, Int32(4)))
        @inbounds y[4, i] = Float32(low4)
        @inbounds y[5, i] = Float32(signed_field(low2, Int32(2)))
        @inbounds y[6, i] = Float32(low2)
    end
    return nothing
end

struct Job{Y,C}
    codes::C
    y::Y
end

Job(work, ::AbstractDict) = begin
    codes = Dev(read(joinpath(work, "in", "codes.uint8.bin")))
    Job(codes, Dev(zeros(Float32, COLUMNS, length(codes))))
end

function launch!(job::Job)
    launch(widths!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))
