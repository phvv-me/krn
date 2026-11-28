# Correctness folder F5 (wrap) in Julia: the wrapping int8 sum, difference and product of each pair of int8 operands, the high byte of a
# pattern the first operand and the low byte the second. Julia's Int8 operators wrap in two's complement, as the plain operators of
# krn do, so the results are the folder's reference as they stand. The results are written as float32, which holds every int8.

share("backend", "device")

const THREADS = 256
const COLUMNS = 3

function wrap_ops!(y, codes)
    i = (wid().x - 1) * THREADS + lid().x
    if i <= size(y, 2)
        pattern = @inbounds codes[i]
        a = reinterpret(Int8, unsafe_trunc(UInt8, pattern >> 0x0008))
        b = reinterpret(Int8, unsafe_trunc(UInt8, pattern))
        @inbounds y[1, i] = Float32(a + b)
        @inbounds y[2, i] = Float32(a - b)
        @inbounds y[3, i] = Float32(a * b)
    end
    return nothing
end

struct Job{Y,C}
    codes::C
    y::Y
end

Job(work, ::AbstractDict) = begin
    codes = Dev(collect(reinterpret(UInt16, read(joinpath(work, "in", "codes.uint16.bin")))))
    Job(codes, Dev(zeros(Float32, COLUMNS, length(codes))))
end

function launch!(job::Job)
    launch(wrap_ops!, THREADS, cld(size(job.y, 2), THREADS), job.y, job.codes)
    return job
end

share("write_y")